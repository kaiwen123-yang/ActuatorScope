"""Compare the original rule, the prespecified secondary budget and an uninformed matched rate."""
import argparse
import numpy as np
from p21_score import compare
from p33_tables import ROOT,RES,receipt,put,sha,paired,SEEDS,LOADS
from p33_model_score import FIELDS

GRID=[0.,.1,.25,.5,.75,.9,1.]


def selections(m):
    assert [q["q"] for q in m["grid"]]==GRID
    raw=min(m["grid"],key=lambda d:d["objective"])
    constrained=[q for q in m["grid"] if q["kept"]>0 and q["tail"]<=0 and q["harm"]<=(m["grid"][-1]["harm"]+1)//2]
    budget=min(constrained,key=lambda d:d["objective"])
    assert raw==m["grid"][m["choice"]] and raw["q"]==1. and budget["q"]==.5
    return raw,budget


def gate(write=False):
    m,d=receipt("gate")
    assert m["plan"]==sha(ROOT/"experiments/phase1/p33_protocol.md")
    assert m["pre"]==sha(RES/"p32_fork.json") and len(set(m["inputs"]))==32 and len(set(m["sources"]))==24
    assert m["train"]==[30122105,30122106] and m["cal"]==30122107 and m["diag"]==30122108
    assert m["loads"]==["cal","diagnosis",*LOADS]
    assert [t["seed"] for t in m["models"]]==SEEDS
    assert all(t["steps"]==t["curve"][-1][0]==768 for t in m["models"])
    raw,budget=selections(m)
    cal=[];summary=[];effects=[];pairs=[]
    groups=[("initial",m["loads"],d)]
    other,f=receipt("repeat")
    assert other["plan"]==sha(ROOT/"experiments/phase1/p33_repeat_plan.md")
    assert other["loads"]=={"nominal":[33122103,1.],"heavy":[33122103,1.65],"shift":[33122104,1.65]}
    assert all(sha(RES/f"p33_{k}.json")==v for k,v in other["source"].items())
    assert len(set(other["inputs"]))==24 and not set(other["inputs"])&set(m["sources"])
    groups.append(("repeat",LOADS,f))
    for phase,names,z in groups:
        x=z["metrics"].astype(float);a=z["actions"]
        on=z["on"];s=z["scores"];tick=z["tick"]
        assert x.shape==(len(names),3,2,2048,6) and a.shape==(*x.shape[:-1],10)
        assert np.isfinite(x).all() and x.min()>=0 and a.min()>=0 and a.max()<7 and np.isfinite(s).all()
        np.testing.assert_allclose(x[...,0],x[...,1]+2*x[...,2]+2*x[...,3]+10*x[...,4],rtol=3e-6,atol=1e-5)
        diff=a[:,:,0]!=a[:,:,1]
        np.testing.assert_array_equal(on,diff.any(-1))
        np.testing.assert_array_equal(tick,np.where(on,diff.argmax(-1),-1))
        np.testing.assert_array_equal(x[:,:,0][~on],x[:,:,1][~on])
        assert tick.max()<=7 and on.shape==s.shape
        for i,key in enumerate(names+["matched"]):
            ix=[i] if i<len(names) else [names.index("nominal"),names.index("heavy")]
            inc=x[ix,:,0];six=x[ix,:,1];mask=on[ix];scores=s[ix]
            unit=lambda t:t.mean((0,1)).reshape(256,8,6).mean(1)
            base=unit(inc);full=unit(six)
            cvar=lambda y:np.sort(y[:,0])[-13:].mean()
            prior=inc.mean((0,1))
            for q in m["grid"]:
                keep=mask&(scores<np.asarray(q["cuts"])[None,:,None])
                count=keep.sum((0,2))
                y=np.where(keep[...,None],six,inc)
                parent=unit(y);delta=parent-base
                gain=delta[:,0].mean();tail=cvar(parent)-cvar(base)
                harm=int((delta[:,0]>1).sum())
                if key=="cal":
                    assert keep.sum()==q["kept"] and mask.sum()==q["events"] and harm==q["harm"]
                    np.testing.assert_allclose([gain,tail,gain+.25*tail+.30*np.maximum(delta[:,0]-1.,0.).mean()],
                                  [q["gap"],q["tail"],q["objective"]],atol=1e-10)
                    cal.append({k:w for k,w in q.items() if k!="cuts"})
                # Each eligible episode equally likely, conditional on seed and view count.
                rate=keep.sum(2)/np.maximum(mask.sum(2),1)
                null=inc+(six-inc)*rate[:,:,None,None]
                null_delta=(unit(null)-base)[:,0].mean()
                vals=y.mean((0,1))
                changes=(y-inc)[...,0].mean((0,2))
                summary.append(dict(phase=phase,load=key,q=q["q"],kept=int(count.sum()),proposed=int(mask.sum()),
                    episodes=mask.size,parents=256,**dict(zip(FIELDS,parent.mean(0))),
                    tail13=cvar(parent),tail_delta=tail,extra_vs_six=cvar(parent)-cvar(full),
                    cost_delta=gain,null_delta=null_delta,selective_minus_null=gain-null_delta,harm1=harm,
                    help1=int((delta[:,0]<-1.).sum()),worst_increase=delta[:,0].max(),worst_parent=int(delta[:,0].argmax())))
                if q["q"] not in (.5,1.):continue
                name="budget" if q["q"]==.5 else "six"
                for ref,values in [("inc",prior)]+([("six",six.mean((0,1))),("rate",null.mean((0,1)))] if name=="budget" else []):
                    for col,metric in enumerate(FIELDS):
                        p=paired(key,name,ref,metric,vals[:,col],values[:,col])
                        pairs.append(dict(phase=phase,**p))
                        if ref=="inc" and col==0:main=p
                effects.append(dict(phase=phase,load=key,model=name,lo=main["lo"],hi=main["hi"],delta=gain,tail=tail,
                    seed5101=changes[0],seed5102=changes[1],seed5103=changes[2],harm1=harm,kept=int(count.sum()),
                    passed=int(main["hi"]<0 and changes.max()<0 and tail<=0 and keep.any()
                     and cvar(parent)<=cvar(full) and harm<=int(((full-base)[:,0]>1.).sum())) if key in ("matched","shift") else ""))
    for k,v in (("calibration",cal),("veto",summary),("veto_effect",effects),("veto_pairs",pairs)):put(k,v,write)


def observer(write=False):
    m,z=receipt("repeat")
    names=m["names"]
    assert names==["weight","both","weight_correct","both_correct"] and m["seeds"]==SEEDS
    y=z["control"].astype(float);a=z["choice"];t=z["trace"].astype(float)
    assert y.shape==(3,3,4,2048,6) and a.shape==(3,3,4,2048,10) and t.shape==(3,3,4,256,10,5)
    assert np.isfinite(y).all() and np.isfinite(t).all() and a.max()<7 and y.min()>=0
    np.testing.assert_allclose(y[...,0],y[...,1]+2*y[...,2]+2*y[...,3]+10*y[...,4],rtol=3e-6,atol=1e-5)
    np.testing.assert_array_equal(a[:,:,:2,:,0],a[:,:,2:,:,0])
    np.testing.assert_array_equal(t[:,:,:2,:,0],t[:,:,2:,:,0])
    summary=[];pairs=[];effect=[];ticks=[]
    for pos,key in enumerate(LOADS+["matched"]):
        ix=[pos] if pos<3 else [0,1]
        costs=y[ix].mean((0,1));obs=t[ix].mean((0,1))
        v=np.concatenate([costs.reshape(4,256,8,6).mean(2),obs[:,:,:,:3].mean(2)],-1)
        labels=[*FIELDS,"state_load","state_motor","state_iq"]
        tails=[]
        for j,name in enumerate(names):
            tails.append(np.sort(v[j,:,0])[-13:].mean())
            summary.append(dict(load=key,model=name,**dict(zip(labels,v[j].mean(0))),tail13=tails[-1],parents=256))
            for l in range(10):
                ticks.append(dict(load=key,model=name,ms=l*20,**dict(zip(labels[-3:],obs[j,:,l,:3].mean(0)))))
        for j,k in ((1,0),(2,0),(3,1),(3,2)):
            for col,metric in enumerate(labels):
                p=compare(key,names[j],names[k],metric,v[j,:,col,None],v[k,:,col,None])
                pairs.append(p)
                if col==0:main=p
                if col==6:state=p
            d=(y[ix,:,j,:,0]-y[ix,:,k,:,0]).mean((0,2))
            change=v[j,:,0]-v[k,:,0]
            effect.append(dict(load=key,model=names[j],reference=names[k],gap=main["difference"],lo=main["lo"],
                      hi=main["hi"],state_gap=state["difference"],state_hi=state["hi"],tail_delta=tails[j]-tails[k],
                      seed5101=d[0],seed5102=d[1],seed5103=d[2],harm1=int((change>1.).sum()),worst=change.max(),
                      passed=int(main["hi"]<0 and state["hi"]<0 and d.max()<0 and tails[j]<=tails[k])))
    for k,r in (("observer",summary),("observer_pairs",pairs),("observer_effect",effect),("observer_ticks",ticks)):put(k,r,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();gate(a.write);observer(a.write)
