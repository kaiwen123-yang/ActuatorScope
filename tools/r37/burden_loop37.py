"""Independent 20-tick feedback. Change only the electrical and transmission price model."""
import sys
import time
import torch as t
import numpy as np
from base37 import D,SEEDS,get,write,save,load,sha,sign,pair
from burden_eval37 import ROOT,TEST,METHODS,VARIANTS,fit,features,mixed,select
import burden_eval37 as evaluate
from burden_data37 import observed,hidden,public,sim
import mpc37 as ctrl
import task37 as task
import joint37 as joint
import fresh_predict37 as pred
import cost37
from suffix_replay37 import dev

OUT=ROOT/'loop'
T=20
RULES=('pulse','retain')


def names(tag,which,seed,rule):
    key=f'{which}_{seed}_{rule}_{tag}'
    return tuple(OUT/(key+suffix)for suffix in ('.npz','_score.npz','.json'))


def natural(tag):
    b=public(tag);z=hidden(tag)
    x=z['x'];packet=b['packet'][:,-1];prev=b['cmd'][:,-1]
    result=[]
    for j in range(T):
        u=dev(packet[:,None],b['ref'][:,j:j+1].astype('f'),prev[:,None].astype('f'),0.)[:,0].astype('d')
        x,y,d=sim.propagate(z['z'],u[:,None],x,prev,160+j,4,True)
        packet=sim.receive(y[:,0],z['noise'][:,j])
        result.append(np.column_stack((u,y[:,0,:6],d[:,0])))
        prev=u
    f=OUT/('dev_'+tag+'.npz')
    save(f,trace=np.stack(result,1))
    write(f.with_suffix('.json'),dict(sha=sha(f),n=len(x),source=sign(__file__,sim.__file__)))


def options(obs,ref,rule,remainder):
    n=len(ref)
    prior=ctrl.base_action(obs,ref)
    if rule=='pulse':
        a=ref.new_tensor(features.data.q.first.RATIOS)[None,:,None].expand(n,-1,3)
        return ctrl.shape(prior,ref,a,'pulse')
    options=joint.proposals(prior,ref,remainder)
    # Compare to the previous policy, retaining dev as candidate 1.
    return t.cat([options[:,1:2],options[:,:1],options[:,2:]],1)


def decide(obs,net,which,rule,ref,remainder):
    n=len(ref)
    offsets=options(obs,ref,rule,remainder)
    paths,mass=obs.preview(ref,offsets)
    before=1 if rule=='retain'else 0
    idx=t.arange(n,device=ref.device)
    effect,worst=ctrl.candidate_scores(paths,mass,ref)
    if which=='raw':
        burden=effect[...,1:]
    else:
        ctx=dict(xs=obs.xs,ms=obs.ms,delay=obs.delay,packet=obs.packet,ref=ref)
        z=features.extract(ctx,paths,mass)
        if which=='envelope':
            burden=t.cat([effect[...,1:],z['phase']],-1)
        else:
            x=z['features']
            analytic=fit.differences(fit.totals(fit.raw(x)))
            if which=='analytic':
                burden=analytic
            else:
                corrected=fit.differences(fit.totals(net(x)))
                burden=mixed(corrected,analytic,which) if which in ('current','shaft')else corrected
    taken=select(burden,effect[...,0])
    chosen=paths[idx,taken]
    first=chosen[:,0,0,0]
    mismatch=(chosen[:,:,0,0]-first[:,None]).abs().amax(1)
    diff=(chosen[...,0]-paths[:,before,...,0]).abs().amax(1)>1.e-7
    phase=t.where(diff.any(1),diff.float().argmax(1)+1,0)
    action=t.where(taken<2,1-taken,taken)if before==1 else taken
    record=t.stack([first,paths[:,before,0,0,0],action.float(),phase.float(),
           effect[idx,taken,0],effect[idx,taken,0],worst[idx,taken,0],mismatch,
           effect[idx,taken,1:].amax(-1),burden[idx,taken].amax(-1)],1)
    return record,offsets[idx,taken]


@t.inference_mode()
def check():
    b=task.public('pilot')
    s=slice(0,16)
    obs=pred.observer('full',pred.network('full',6101),b,s)
    ref=bank_ref(b['ref'][s,:10])
    first,_=decide(obs,None,'raw','pulse',ref,None)
    pred_first=ctrl.plan(obs,ref,'pulse')
    t.testing.assert_close(first[:,:4],pred_first[:,:4],rtol=1.e-6,atol=1.e-6)
    remainder=t.zeros_like(ref)
    remainder[:,:4]=ref.new_tensor([.012,-.009,-.006,.003])
    folded,tail=decide(obs,None,'envelope','retain',ref,remainder)
    standard,res,_=joint.plan(obs,ref,'retain_dense',remainder)
    t.testing.assert_close(folded[:,:4],standard[:,:4],rtol=1.e-6,atol=1.e-6)
    t.testing.assert_close(tail,res)
    m=fit.network(6101,'paired')
    for version in ('analytic','paired','shaft','current'):
        r,v=decide(obs,m,version,'retain',ref,remainder)
        assert t.isfinite(r).all()and r[:,7].max()<1e-6 and r[:,9].max()<=1.e-7
    write(OUT/'check.json',dict(arms=16,first_gap=float(abs(first[:,0]-pred_first[:,0]).max()),
             inherited_gap=float(abs(folded[:,0]-standard[:,0]).max()),source=sign(__file__,evaluate.__file__)))


def bank_ref(x):
    return features.bank.tensor(x)


@t.inference_mode()
def run(which,seed,rule):
    observer=pred.network('full',seed)
    netname='paired'if which in ('current','shaft')else which
    net=fit.network(seed,netname) if netname in VARIANTS else None
    source=pred.signature('full',seed)
    source.update(sign(__file__,evaluate.__file__,fit.__file__,features.__file__,cost37.__file__))
    if net is not None:
        source['effort']=sha(fit.model_path(seed,netname))
    for tag in TEST:
        f,store,stamp=names(tag,which,seed,rule)
        if stamp.exists():
            rec=get(stamp)
            assert rec['source']==source and rec['trace']==sha(f) and rec['score']==sha(store)
            continue
        b=observed(tag)
        z=hidden(tag)
        start=time.perf_counter()
        obs=pred.observer('full',observer,b,slice(None))
        ref=bank_ref(b['ref'])
        x=z['x']
        prev=b['cmd'][:,-1]
        remainder=t.zeros_like(ref[:,:T])
        trace=[];decision=[]
        for j in range(T):
            window=ref[:,j:(T if rule=='retain'else j+10)]
            record,schedule=decide(obs,net,which,rule,window,remainder)
            remainder=schedule[:,1:]
            raw=record.cpu().numpy()
            u=raw[:,0].astype('d')
            assert np.isfinite(raw).all() and raw[:,7].max()<1.e-6 and raw[:,9].max()<=1.e-7
            assert np.max(abs(u))<=.150001 and np.max(abs(u-prev))<=.047001
            if tag=='shift':
                same=z['z'][1::2,16]>=160+j
                np.testing.assert_allclose(u[::2][same],u[1::2][same],atol=1.e-6,rtol=0.)
            x,y,d=sim.propagate(z['z'],u[:,None],x,prev,160+j,4,True)
            trace.append(np.column_stack((u,y[:,0,:6],d[:,0])))
            decision.append(raw)
            packet=sim.receive(y[:,0],z['noise'][:,j])
            if j+1<T:
                obs.read(u,packet)
            prev=u
        trial=dict(trace=np.stack(trace,1),decision=np.stack(decision,1))
        save(f,**trial)
        base=OUT/f'dev_{tag}.npz'
        assert get(base.with_suffix('.json'))['sha']==sha(base)
        reference=load(base)
        goal=b['ref'][:,:T].astype('d')
        past=z['past']
        actual=cost37.compare(trial,reference,goal,past)
        diff=cost37.costs(reference['trace'],goal,past)-cost37.costs(trial['trace'],goal,past)
        bad=(diff[:,1:9]<-1.e-7).any(1)|(diff[:,10:]<-1.e-7).any(1)
        actual['qualified']=pair(diff[:,0]*(~bad))
        np.testing.assert_array_equal(bad.reshape(-1,2).any(1),actual['any_failed'])
        assert all(np.isfinite(v).all()for v in actual.values())
        save(store,**actual)
        write(stamp,dict(source=source,trace=sha(f),score=sha(store),base=sha(base),
                         seconds=time.perf_counter()-start))
        print(which,seed,rule,tag,'verified',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='check':
        check()
    elif sys.argv[1]=='base':
        for tag in TEST:
            natural(tag)
    else:
        run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
