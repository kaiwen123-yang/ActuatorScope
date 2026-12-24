"""Matched delay compensation and service-time replays for C13.
No new model weights. One actual command and sensor packet per tick.
"""
import sys
import time
from copy import copy
import numpy as np
import torch as t
from base37 import D,SEEDS,get,sha,load,save,write,pair,sign
import online37 as api
import latency37 as rate
from latency37 import T,SIZE,COUNT,data,visible,dev
import laws37 as laws
import mpc37 as ctrl
import motor37

OUT=D/'application'
GAP=4


class Uncorrected:
    """Each branch still advances the same physical model and emits a virtual measurement."""
    def advance_worlds(self,state,u,reference):
        return state,reference


class SingleBank:
    def __init__(self,observer,use_network):
        self.a=observer.filter
        self.learned=use_network

    def preview(self,target,corrections):
        a=self.a
        n,k,h=corrections.shape
        assert n==1
        x=np.repeat(a.states[None],k,0)
        delay=np.repeat(a.delay[None],k,0)
        state=motor37.copies(a.state,k) if self.learned else None
        mass=(a.weights if self.learned else a.evidence.mass)
        packet=api.tensor(a.last).expand(k,8,3)
        previous=api.tensor(delay[...,1])
        memory=t.zeros_like(previous)
        params=ctrl.params(k,'cpu')[:,None]
        path=[]
        for j in range(h):
            u,memory=laws.action(packet,target[:,j],memory,previous,params,corrections[0,:,j:j+1])
            if self.learned:
                state,y=a._step(state,x,delay,u.numpy())
            else:
                y=np.empty((k,8,6),'f')
                used=np.ascontiguousarray(u.numpy())
                a.advance(k,a.threads,*api.ptr(a.models,x,delay,used,y))
            y=api.tensor(y)
            packet=laws.quantized(y[...,:3])
            path.append(t.cat([u[...,None],y],-1))
            previous=u
        return t.stack(path,2)[None],api.tensor(mass)[None]


def endpoint(motor,name):
    if name in ('port','cloud'):
        return SingleBank(motor,name=='port')
    read=motor.snapshot()
    if name=='weighted':
        read.net=Uncorrected()
    return read


def load_record(name,seed,tag,start):
    f=rate.OUT/f'{name}_{seed}_{tag}_{start}.npz'
    assert sha(f)==get(f.with_suffix('.json'))['trace']
    return load(f,'g4_project_trace','g4_project_latency')


@t.inference_mode()
def simulate(initial,context,name,service):
    motor=rate.duplicate(initial)
    x,parameters,noise,target,previous,packet=context
    correction=np.zeros(T,'f')
    pending=None
    elapsed=[];arrived=[];used=[]
    trace=[];skipped=0;slow=0
    for j in range(T):
        if pending is not None and pending[0]==j:
            _,start,order=pending
            end=start+len(order)
            if j<end:
                correction[j:end]=order[j-start:]
                arrived.append(j)
            pending=None
        if j%GAP==0 and j+GAP<T:
            if pending is not None:
                skipped+=1
            else:
                tic=time.perf_counter()
                snapshot=endpoint(motor,name)
                planned=j+GAP
                new,gain,index=rate.decide(snapshot,target,correction,planned,'project',GAP)
                elapsed.append(1000*(time.perf_counter()-tic))
                # Timing is applied only AFTER the choice. No known service time enters a preview.
                interval=max(GAP,int(np.ceil(service[j//GAP]/20.)))
                slow+=int(interval>GAP)
                pending=(j+interval,planned,new)
                used.append(index)
        u=dev(packet[None,None],target[j:j+1,None],previous[None,None].astype('f'),
                correction[j:j+1,None])[0,0]
        assert abs(u-previous)<.047001 and abs(u)<=.150001
        x,y,d=data.sim.propagate(parameters,np.array([[u]],'d'),x,np.array([previous]),160+j,4,True)
        packet=data.sim.receive(y[0,0],noise[j])
        motor.observe(u,packet)
        previous=u
        trace.append(np.r_[u,y[0,0,:6],d[0,0]])
    assert len(elapsed)+skipped==4
    return np.stack(trace),np.array([len(elapsed),skipped,slow,len(arrived),np.mean(elapsed)])


def power_rule(name,seed):
    if name=='cloud':return ('cloud',)
    if name=='port':return ('port','weighted')
    return (name+'_fast',name+'_slow')


def one(name,seed,tag,start,check=False):
    t.set_num_threads(1)
    assert not t.cuda.is_available()
    net=api.estimators(max(6101,seed),composed=name=='composed')
    b=visible(tag)
    h=data.hidden(tag)
    base=rate.ORIGINAL/f'dev_{tag}.npz'
    assert get(base.with_suffix('.json'))['sha']==sha(base)
    baseline=load(base,'trace')['trace']
    count=4 if check else SIZE
    timelines={}
    candidate=power_rule(name,seed)
    if name in ('full','composed'):
        offset=(start+COUNT//2)%COUNT
        for profile,k in zip(candidate,('full','composed')):
            src=load_record(k,seed,tag,offset)
            timelines[profile]=src['g4_project_latency'][::2]
        original=load_record(name,seed,tag,start)['g4_project_trace']
    else:
        for profile in candidate:
            timelines[profile]=np.zeros((SIZE,4))
    results={};times={}
    idx=np.arange(start*2,(start+count)*2)
    for j,i in enumerate(idx):
        u=rate.initial_state(net,b,i)
        context=(h['x'][i:i+1],h['z'][i:i+1],h['noise'][i],b['ref'][i,:T],
                   b['cmd'][i,-1],b['packet'][i,-1])
        for mode in candidate:
            service=timelines[mode][j//2]
            solver=mode if name in ('cloud','port')else name
            trajectory,time_data=simulate(u,context,solver,service)
            np.testing.assert_array_equal(trajectory[:GAP],baseline[i,:GAP])
            if name in ('full','composed')and np.max(service)<=80:
                # Same materialized clock must match the original controlled trial.
                np.testing.assert_array_equal(trajectory,original[j])
            if check and name in ('full','composed'):
                trial,_=simulate(u,context,solver,np.zeros(4))
                np.testing.assert_array_equal(trial,original[j])
                late,counts=simulate(u,context,solver,np.full(4,121.))
                assert (counts[:4]==[2,2,2,2]).all()
                np.testing.assert_array_equal(late[:7],baseline[i,:7])
            results.setdefault(mode,[]).append(trajectory)
            times.setdefault(mode,[]).append(time_data)
    if check:
        print(name,tag,len(idx),flush=True)
        return
    out={};all_traces={}
    reference=rate.cost37.costs(baseline[idx],b['ref'][idx,:T].astype('d'),h['past'][idx])
    for mode in candidate:
        trajectory=np.stack(results[mode])
        if tag=='unannounced':
            mask=np.arange(T)[None]<=h['z'][idx[1::2],16:17]-160
            np.testing.assert_allclose(trajectory[::2,:,0][mask],trajectory[1::2,:,0][mask],atol=1.e-6,rtol=0.)
        all_traces[mode]=trajectory
        delta=reference-rate.cost37.costs(trajectory,b['ref'][idx,:T].astype('d'),h['past'][idx])
        violated=(delta[:,1:9]<-1.e-7).any(-1)|(delta[:,10:]<-1.e-7).any(-1)
        pack=lambda x:x.reshape(-1,2).any(1).astype(float)
        out[mode+'_delta']=pair(delta)
        out[mode+'_failed']=pack(violated)
        out[mode+'_harm']=pack(delta[:,0]<-1.e-7)
        out[mode+'_qualified']=pair(delta[:,0]*(~violated))
        out[mode+'_timing']=pair(np.stack(times[mode]))
    key=f'{name}_{seed}_{tag}_{start}'
    f=OUT/f'{key}.npz'
    p=OUT/f'{key}_score.npz'
    save(f,**all_traces)
    save(p,**out)
    write(f.with_suffix('.json'),dict(source=sign(__file__,rate.__file__,api.__file__),
                           trace=sha(f),score=sha(p),parents=count))
    print(key,'verified',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='check':
        for name in ('cloud','port','full','composed'):
            one(name,6101,'wave',0,True)
        write(OUT/'pilot.json',dict(models=4,parents=4,step_ms=20,shift_ms=121,
                     ideal_identical=True,deferred=True,source=sha(__file__)))
    else:
        one(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
