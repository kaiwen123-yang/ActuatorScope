"""Two-rate closed-loop simulation. A dev law runs every 20 ms, while planning spans several packets.

Delay is measured here in logical sensor periods, never as a process timeout.
"""
import sys
import time
from copy import copy,deepcopy
import numpy as np
import torch as t
from base37 import D,SEEDS,sha,sign,get,load,save,write
import mpc37 as mpc
import joint37
import online37 as api
from suffix_replay37 import dev
from fresh_control37 import data,visible,T,OUT as ORIGINAL
import cost37

OUT=D/'latency'
GAPS=(4,8)
STRATEGIES=('stale','project','fresh')
COUNT=256
SIZE=32


def duplicate(motor):
    # Copy only the live state. Decoder, Sobol design, and native libraries are read-only.
    twin=copy(motor)
    src=motor.filter
    a=copy(src)
    for k in ('models','states','delay','last','buffer','measurement','initial','theta','weights'):
        setattr(a,k,getattr(src,k).copy())
    a.evidence=deepcopy(src.evidence)
    twin.filter=a
    return twin


def proposals(target,remainder):
    # Same set of residual policies for every comparator. Never access the
    # packet at a future application time to construct a candidate.
    h=len(target)
    knots=t.tensor(joint37.KNOTS,dtype=t.float32)
    direction=np.sign(float(target[0]))
    knots[-1]=t.tensor([.35*direction,-.22*direction,.1*direction])
    x=t.arange(h,dtype=t.float32)
    a=(1.-x/3.).clamp_min(0.)
    b=t.minimum(x/3.,(7.-x)/4.).clamp(0.,1.)
    c=t.minimum((x-3.)/4.,(9.-x)/2.).clamp(0.,1.)
    wave=(.042*knots[:,:1]*a+.035*knots[:,1:2]*b+.035*knots[:,2:]*c)
    return t.cat((api.tensor(remainder)[None],t.zeros(1,h),wave),0)


@t.inference_mode()
def decide(snap,task,committed,arrival,strategy,gap):
    h=min(10,T-arrival)
    future=task[arrival:arrival+h]
    actions=proposals(future,committed[arrival:arrival+h])
    lead=gap if strategy=='project'else 0
    if lead:
        frozen=api.tensor(committed[arrival-lead:arrival])
        controls=t.cat((frozen[None].expand(len(actions),-1),actions),1)
    else:
        controls=actions
    outcome,w=snap.preview(api.tensor(task[arrival-lead:arrival+h])[None],controls[None])
    if lead:
        # Every candidate owns the same unchangeable prefix under one world.
        assert (outcome[:,:,:,:lead]-outcome[:,:1,:,:lead]).abs().max()<2.e-5
    value,_=mpc.candidate_scores(outcome[:,:,:,lead:],w,api.tensor(future)[None])
    selected,_=mpc.choose(value)
    idx=int(selected[0])
    return actions[idx].numpy().copy(),float(value[0,idx,0]),idx


def episode(initial,context,gap,strategy,check=False):
    motor=duplicate(initial)
    state,params,noise,target,start,packet=context
    prev=start
    residual=np.zeros(T,'f')
    queue=None
    traj=[];timing=[];expected=[];selected=[]
    for j in range(T):
        if j%gap==0:
            if queue is not None:
                residual[j:j+len(queue)]=queue
                queue=None
            # The fresh-information reference decides at the same application
            # ticks. It is unattainable with positive planning latency.
            cut=j if strategy=='fresh' else j+gap
            if gap<=cut<T:
                begin=time.perf_counter()
                snapshot=motor.snapshot()
                order,gain,index=decide(snapshot,target,residual,cut,strategy,gap)
                timing.append(1000*(time.perf_counter()-begin))
                expected.append(gain);selected.append(index)
                if strategy=='fresh':
                    residual[cut:cut+len(order)]=order
                else:
                    queue=order
        command=dev(packet[None,None],target[j:j+1,None],prev[None,None].astype('f'),
                    residual[j:j+1,None])[0,0]
        u=np.array([command],dtype='d')
        state,y,d=data.sim.propagate(params,u[:,None],state,np.array([prev]),160+j,4,True)
        packet=data.sim.receive(y[0,0],noise[j])
        motor.observe(command,packet)
        if check:
            assert np.abs(command-prev)<=.047001 and np.abs(command)<=.150001
        traj.append(np.r_[u,y[0,0,:6],d[0,0]])
        prev=command
    assert len(timing)==(T-1)//gap
    return np.array(traj),np.array(timing),np.array(expected),np.array(selected)


def initial_state(nets,b,i):
    u=b['cmd'][i]
    p=b['packet'][i]
    cal={k[4:]:v[i:i+1] for k,v in b.items() if k.startswith('fit_')}
    motor=api.Online(nets,u[:48],p[:48],cal,threads=1)
    for sent,sense in zip(u[48:],p[48:]):
        motor.observe(sent,sense)
    return motor


def evaluate(name,seed,tag,start,count,check=False):
    assert not t.cuda.is_available()
    nets=api.estimators(seed,name=='composed')
    if check:
        import task37
        b=task37.public('pilot')
        h=load(task37.files('pilot')[1])
    else:
        b=visible(tag)
        h=data.hidden(tag)
        baseline=ORIGINAL/f'dev_{tag}.npz'
        assert sha(baseline)==get(baseline.with_suffix('.json'))['sha']
        base=load(baseline)['trace']
    raw={}
    idx=np.arange(start*2,(start+count)*2)
    for i in idx:
        motor=initial_state(nets,b,i)
        context=(h['x'][i:i+1],h['z'][i:i+1],h['noise'][i],b['ref'][i,:T],
                 b['cmd'][i,-1],b['packet'][i,-1])
        original=motor.filter.last.copy()
        for gap in GAPS:
            for mode in STRATEGIES:
                group=f'g{gap}_{mode}'
                q=episode(motor,context,gap,mode,check)
                if not check:
                    np.testing.assert_array_equal(q[0][:gap],base[i,:gap])
                for k,v in zip(['trace','latency','prediction','choice'],q):
                    raw.setdefault(group+'_'+k,[]).append(v)
                np.testing.assert_array_equal(original,motor.filter.last)
            if check:
                a=raw[f'g{gap}_project_trace'][-1]
                for mode in ('stale','fresh'):
                    np.testing.assert_array_equal(a[:gap],raw[f'g{gap}_{mode}_trace'][-1][:gap])
                # Data after the cut must have no effect on the proposal locked at time zero.
                new_noise=context[2].copy()
                new_noise[:gap,:]=new_noise[:gap,:]+np.array([.001,.021,.01])
                alternative=episode(motor,(*context[:2],new_noise,*context[3:]),gap,'project',True)
                np.testing.assert_array_equal(alternative[3][0],raw[f'g{gap}_project_choice'][-1][0])
                np.testing.assert_array_equal(alternative[2][0],raw[f'g{gap}_project_prediction'][-1][0])
    raw={k:np.stack(v)for k,v in raw.items()}
    if check:
        write(OUT/'pilot.json',dict(arms=len(idx),clocks=list(GAPS),same_prefix=True,
              locked_before_noise=True,frames=T,source=sign(__file__,api.__file__),
              latency={k:np.round(v.mean(),4) for k,v in raw.items()if k.endswith('latency')}))
        return
    f=OUT/f'{name}_{seed}_{tag}_{start}.npz'
    save(f,**raw)
    # Read actual outcomes only at the independent scoring stage.
    result={}
    target=b['ref'][idx,:T].astype('d')
    past=h['past'][idx]
    original=cost37.costs(base[idx],target,past)
    for gap in GAPS:
        for mode in STRATEGIES:
            prefix=f'g{gap}_{mode}_'
            a=raw[prefix+'trace']
            if tag=='unannounced':
                cut=h['z'][idx[1::2],16]-160
                mask=np.arange(T)[None]<=cut[:,None]
                np.testing.assert_allclose(a[::2,:,0][mask],a[1::2,:,0][mask],atol=1.e-6,rtol=0.)
            gain=original-cost37.costs(a,target,past)
            different=abs(a[...,0]-base[idx,:,0])>1.e-7
            count_diff=different.sum(1)
            breach=(gain[:,1:9]<-1.e-7).any(1)|(gain[:,10:]<-1.e-7).any(1)
            harmful=gain[:,0]<-1.e-7
            first=np.where(count_diff>0,different.argmax(1)+1,0)
            group=lambda x:x.reshape(-1,2).any(1).astype(float)
            average=lambda x:(x[::2]+x[1::2])*.5
            result[prefix+'delta']=average(gain)
            result[prefix+'failed']=group(breach)
            result[prefix+'harm']=group(harmful)
            result[prefix+'change']=average((count_diff>0).astype(float))
            result[prefix+'clean']=average(((gain[:,0]>.01)&~breach).astype(float))
            result[prefix+'first']=np.bincount(first,minlength=T+1)
            result[prefix+'latency']=raw[prefix+'latency']
    file=OUT/(f.stem+'_score.npz')
    save(file,**result)
    write(f.with_suffix('.json'),dict(parents=count,trace=sha(f),score=sha(file),
        source=sign(__file__,api.__file__,data.__file__),baseline=sha(baseline)))
    print(f.stem,'verified',count,flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='pilot':evaluate('composed',6101,'pilot',0,2,True)
    else:evaluate(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),SIZE)
