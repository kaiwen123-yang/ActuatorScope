"""Matched, independently executed control experiments on the four new development roots."""
import sys
import time
import numpy as np
import torch as t

from base37 import get,write,load,save,sha,sign
from fresh_predict37 import ROOT,METHODS,DOUBLE,network,signature,observer,visible
import fresh37 as data
import bank37 as bank
import mpc37 as ctrl
import interval37 as interval
import joint37 as joint
import cost37
from suffix_replay37 import dev

OUT=ROOT/'control'
T=20
MAIN=('cloud','equal','gru37','port','gruclosed','portclosed','full','moment','direct','composed')
STUDY=('constant','nolabel','uncoupled')
DENSE=('cloud','equal','port','gru37','moment')


def rules(name):
    if name in STUDY:
        return ('retain_dense',)
    base=('shape','retain_dense','restart_dense','pulse')
    return (*base,'both','mid') if name in DENSE else base


def files(name,seed,rule,tag):
    k=f'{name}_{seed}_{rule}_{tag}'
    return tuple(OUT/(k+end)for end in ('.npz','_score.npz','.json'))


class Plant:
    """Only the scoring object owns hidden coordinates. It releases one packet at a time."""
    def __init__(self,tag):
        truth=data.hidden(tag)
        self.x=truth['x']
        self.z=truth['z']
        self.noise=truth['noise']
        self.j=0

    def tick(self,action,previous):
        self.x,y,d=data.sim.propagate(self.z,action[:,None],self.x,previous,160+self.j,4,True)
        current=data.sim.receive(y[:,0],self.noise[:,self.j])
        self.j+=1
        return current,np.column_stack((action,y[:,0,:6],d[:,0]))


def action(packet,target,prev):
    return dev(packet[:,None],target[:,None].astype('f'),prev[:,None].astype('f'),0.)[:,0]


def reference(tag):
    v=data.public(tag)
    obj=Plant(tag)
    packet=v['packet'][:,-1]
    prev=v['cmd'][:,-1]
    out=[]
    for j in range(T):
        issued=action(packet,v['ref'][:,j],prev).astype('d')
        packet,step=obj.tick(issued,prev)
        out.append(step)
        prev=issued
    trace=np.stack(out,1)
    f=OUT/f'dev_{tag}.npz'
    save(f,trace=trace)
    write(f.with_suffix('.json'),dict(source=sign(__file__,data.__file__,data.sim.__file__),
         sha=sha(f),hidden=sha(data.paths(tag)[1]),rows=len(trace)))
    print('dev',tag,len(trace),flush=True)


@t.inference_mode()
def control(name,seed,rule,tag,net):
    raw,summary,stamp=files(name,seed,rule,tag)
    source=signature(name,seed)
    source.update(sign(__file__,interval.__file__,cost37.__file__))
    f=OUT/f'dev_{tag}.npz'
    ref=get(f.with_suffix('.json'))
    assert sha(f)==ref['sha'] and sha(data.paths(tag)[1])==ref['hidden']
    if stamp.exists():
        done=get(stamp)
        assert done['source']==source and done['base']==ref['sha']
        assert done['trace']==sha(raw) and done['summary']==sha(summary)
        return
    data0=visible(tag)
    n=len(data0['cmd'])
    obj=Plant(tag)
    packet=data0['packet'][:,-1]
    prev=data0['cmd'][:,-1]
    target=bank.tensor(data0['ref'])
    stored=target.new_zeros(n,T)
    z=[];history=[];elapsed=[]
    start=time.perf_counter()
    begin=start
    obj0=observer(name,net,data0,slice(None))
    for j in range(T):
        if rule in ('pulse','shape'):
            record=ctrl.plan(obj0,target[:,j:j+10],rule)
        elif rule in ('both','mid'):
            record=interval.choose(obj0,target[:,j:j+10],rule)
        else:
            record,proposed,_=joint.plan(obj0,target[:,j:T],rule,stored)
            stored=proposed[:,1:]
        arr=record.cpu().numpy()
        elapsed.append(time.perf_counter()-begin)
        assert np.isfinite(arr).all() and arr[:,7].max()<1.e-6
        proto=action(packet,data0['ref'][:,j],prev)
        np.testing.assert_allclose(arr[:,1],proto,rtol=0.,atol=1.e-6)
        sent=arr[:,0].astype('d')
        assert np.max(abs(sent))<=.150001 and np.max(abs(sent-prev))<=.047001
        # All pre-disturbance choices must agree on identical twins. Checked only
        # from the evaluation side, never used to generate a proposal.
        if tag=='unannounced':
            mask=obj.z[1::2,16]>=160+j
            np.testing.assert_allclose(sent[::2][mask],sent[1::2][mask],atol=1.e-6,rtol=0.)
        packet,wave=obj.tick(sent,prev)
        z.append(arr)
        history.append(wave)
        prev=sent
        if j+1!=T:
            begin=time.perf_counter()
            obj0.read(sent,packet)
    trial=dict(trace=np.stack(history,1),decision=np.stack(z,1),seconds=np.array(elapsed))
    save(raw,**trial)
    # Only after committing the complete trajectory can its outcome enter an assessment.
    known=load(f)
    score=cost37.compare(trial,known,data0['ref'][:,:T].astype('d'),data.hidden(tag)['past'])
    assert score['first_hist'].sum()==n and all(np.isfinite(v).all()for v in score.values())
    save(summary,**score)
    seconds=time.perf_counter()-start
    write(stamp,dict(source=source,base=ref['sha'],trace=sha(raw),summary=sha(summary),
                  seconds=seconds,parents=n//2,observer=sha(data.paths(tag)[2])))
    print(name,seed,rule,tag,'executed',n,round(seconds,2),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='dev':
        for tag in data.P2:
            reference(tag)
    else:
        name,seed,rule=sys.argv[1],int(sys.argv[2]),sys.argv[3]
        assert name in (*MAIN,*STUDY)and rule in rules(name)
        net=network(name,seed)
        for tag in data.P2:
            control(name,seed,rule,tag,net)
