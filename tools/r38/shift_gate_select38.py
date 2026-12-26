"""Past-only, two-timescale fault evidence and direction selection; no true firmware fields."""
import sys,hashlib,time
from pathlib import Path
import numpy as np
import torch as t
from core38 import D,SRC,SEEDS,read,write,sha,save,signed,load
from adapt38 import describe,tensor,apply,options,ANCHORS,SCALAR,setup
import adapt38 as old
from shift_gate_data38 import ROOT,LEVELS,REQUIRED,NOMINAL,CASES,get,bounded,ad,export
from after38 import wait_stage
import latent_predict38 as pred
import transfer38 as real

MODES=("nominal","previous","persistent","selective")
CUT=ROOT/"stats/threshold.json"
RECORD=ROOT/"records"


def model_version():
    return dict(source=signed(__file__,old.__file__,SRC/"shift_gate_data38.py"),
        parameters={str(k):pred.signature("belief",k)for k in SEEDS},
        anchors=sha(ROOT/"stats/inputs.json"),bank=hashlib.sha256(options().tobytes()).hexdigest())


@t.inference_mode()
def score(net,v,calibration):
    mass,z=describe(net,v)
    indices=t.tensor((*ANCHORS,152),device=z.device)
    n,q=len(z),len(indices)
    step=indices[:,None]+t.arange(6,device=z.device)
    previous=tensor(v["cmd"])
    actions=previous[:,step].reshape(n*q,1,6)
    past=previous[:,indices-1].reshape(-1)
    truth=tensor(v["packet"])[:,step]
    before=z[:,indices-49].reshape(n*q,6,24)
    w=mass[:,indices-49].reshape(n*q,6)
    theta=tensor(options()[:1] if calibration else options())
    parts=[]
    for bank in theta.split(24):
        y=apply(before,past,actions.expand(-1,len(bank),-1),bank[None].expand(n*q,-1,-1))
        avg=(w[:,None,:,None,None]*y[...,1:4]).sum(2).reshape(n,q,len(bank),6,3)
        pen=(((avg-truth[:,:,None])/tensor(SCALAR)).square()+1.).sqrt()-1.
        parts.append(pen.mean(3))
    matrix=t.cat(parts,2)
    early=matrix[:,:9].mean(1)
    recent=matrix[:,9:12].mean(1)
    result=dict(early=early[:,0].mean(-1),recent=recent[:,0].mean(-1))
    if not calibration:
        best=early.mean(-1).argmin(1)
        last=recent.mean(-1).argmin(1)
        def accept(picks,values):
            take=values[t.arange(n,device=z.device),picks]
            prior=values[:,0]
            agree=(take.mean(1)<=.95*prior.mean(1))&(take<=1.1*prior).all(1)
            return t.where(agree,picks,0)
        result["previous"]=accept(best,recent)
        result["candidate"]=accept(last,matrix[:,12])
    return {k:v.cpu().numpy()for k,v in result.items()}


def histories(tag,kind,seed):
    return real.inputs(kind) if tag=="ak" else get(tag,kind)


def evaluate(nets,tag,kind,seed,calibration):
    v=histories(tag,kind,seed)
    n=len(v["cmd"])
    who=ad.assign(tag) if tag!="ak" else np.full(n,seed)
    scores={}
    for k in SEEDS:
        indices=np.flatnonzero(who==k)
        for j in range(0,len(indices),96):
            a=indices[j:j+96]
            val=score(nets[k],{q:x[a] for q,x in v.items()if q in
                       ("cmd","packet","rx","coast","evidence","context")},calibration)
            for field,u in val.items():
                if field not in scores:
                    scores[field]=np.empty(n,u.dtype)
                scores[field][a]=u
    return scores


def calibrate(nets,version):
    if CUT.exists():
        assert read(CUT)["source"]==version
        return
    results=[]
    tags={}
    for tag in NOMINAL:
        a=evaluate(nets,tag,"standard",0,True)
        val=np.maximum(a["early"],a["recent"]).reshape(-1,2).max(1)
        for c in LEVELS:
            k=int((val>c).sum())
            test,ok=bounded(k,len(val))
            results.append(dict(group=tag,cutoff=c,alarms=k,parents=len(val),proportion=k/len(val),
                score=test,threshold=REQUIRED,acceptable=int(ok)))
        f=RECORD/f"{tag}.npz"
        save(f,values=val)
        tags[tag]=sha(f)
        print("calibration",tag,flush=True)
    eligible=[float(c)for c in LEVELS if all(row["acceptable"] for row in results if row["cutoff"]==c)]
    cutoff=min(eligible)if eligible else None
    table=ROOT/"stats/calibration.csv"
    export(table,results)
    write(CUT,dict(source=version,cutoff=cutoff,files=tags,summary=sha(table)))
    print("fixed threshold",cutoff,flush=True)


def decide(netvals,threshold):
    cut=threshold if threshold is not None else np.inf
    early=netvals["early"]>cut
    late=(~early)&(netvals["recent"]>cut)
    frozen=np.where(early,netvals["previous"],0)
    active=np.where(late,netvals["candidate"],frozen)
    return dict(**netvals,nominal=np.zeros_like(frozen),persistent=frozen,selective=active,
                early_alarm=early,recent_alarm=late)


def main():
    setup()
    nets={s:pred.network("belief",s) for s in SEEDS}
    ver=model_version()
    calibrate(nets,ver)
    seal=read(CUT)
    assert seal["summary"]==sha(ROOT/"stats/calibration.csv")
    catch={}
    table=[]
    for tag,kind,seed in [*((tag,kind,0)for tag,kind in CASES),
                *(("ak",wave,s) for wave in real.wave.WAVES for s in SEEDS)]:
        name=f"{tag}_{kind}_{seed}"
        f=RECORD/(name+".npz")
        m=f.with_suffix(".json")
        if not m.exists():
            a=evaluate(nets,tag,kind,seed,False)
            d=decide(a,seal["cutoff"])
            if tag.endswith("future"):
                for x in d.values():
                    np.testing.assert_array_equal(x[::2],x[1::2])
            save(f,**d)
            write(m,dict(threshold=sha(CUT),data=sha(f)))
        assert sha(f)==read(m)["data"] and sha(CUT)==read(m)["threshold"]
        d=load(f)
        first,last=d["early_alarm"],d["recent_alarm"]
        actual=d["selective"]!=0
        assert not (actual&~(first|last)).any() and not(first&last).any()
        parents=lambda val: "n/a" if tag=="ak" else int(val.reshape(-1,2).any(1).sum())
        table.append(dict(group=tag,profile=kind,seed=seed,histories=len(first),
            prior_mean=d["early"].mean(),recent_mean=d["recent"].mean(),early=int(first.sum()),
            recent=int(last.sum()),alarm_parents=parents(first|last),previous=int((d["previous"]>0).sum()),
            persistent=int((d["persistent"]>0).sum()),selective=int(actual.sum()),
            corrected_parents=parents(actual),local=int((last&actual).sum())))
        catch[name]=sha(m)
        print(name,"locked",flush=True)
    assert len(catch)==18 and ver==model_version()
    export(ROOT/"stats/accepted.csv",table)
    write(ROOT/"stats/chosen.json",dict(version=ver,items=catch,threshold=sha(CUT)))


def pilot():
    setup()
    model=pred.network("belief",6101)
    v=old.legal("pilot",32)
    a=score(model,v,False)
    ref=old.select(model,v)
    np.testing.assert_allclose(a["early"],ref["calibration_before"].mean(1).cpu().numpy(),rtol=1.e-5,atol=1.e-6)
    np.testing.assert_array_equal(a["previous"],ref["guard"].cpu().numpy())
    b=score(model,v,True)
    for k in b:
        np.testing.assert_array_equal(a[k],b[k])
    other={k:x.copy()for k,x in v.items()}
    for k in ("cmd","packet","rx","coast"):
        other[k][:,-2:]*=-.6
    c=score(model,other,False)
    for k in c:
        np.testing.assert_array_equal(c[k],a[k])
    assert not decide(a,None)["selective"].any()
    print("verified pilot",len(a["early"]))


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        pilot()
    else:
        if sys.argv[1:]==["after"]:
            wait_stage("gatedata")
        main()
