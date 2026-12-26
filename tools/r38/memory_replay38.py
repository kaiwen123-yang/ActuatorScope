"""Independently replay each accepted M policy prefix and compare signed per-parent outcomes."""
import sys
import numpy as np
from scipy.stats import t
from core38 import DOC,D,read,write,save,load,sha,signed
import memory_control38 as ctrl
from memory_control38 import C,S,LOOP,KINDS,LOCK,JOBS,RULES,ORDERS,paths,data
from program_replay38 import ledger,baseline,METRICS
import control_audit38 as checks
import closed38 as sim
import memory_queue38 as mq
from queue38 import add,test
from after38 import wait_stage

BASE=C/"ledger"
BASE.mkdir(exist_ok=True)
TABLES=("memory_control","memory_sample","memory_updates","memory_guard","memory_burdens","memory_requests")


def source():
    return {**ctrl.source(),**signed(__file__,checks.__file__)}


def tape(tag,kind):
    return BASE/f"{tag}_{kind}.npz"


def steps(tag,kind):
    head=read(LOCK)
    assert head["source"]==ctrl.source() and head["arms"]==262144
    i=KINDS.index(kind)
    v,h=[ctrl.pred.profile(data(tag,truth),i)for truth in (False,True)]
    y0,price=baseline(kind,v,h)
    records=[]
    for rule,m in JOBS:
        signed_row=ctrl.stamp(rule,m)
        assert head["files"][signed_row.name]==sha(signed_row)
        f=ctrl.path(rule,m,tag,kind)
        p=f.with_suffix(".json")
        assert read(signed_row)["files"][p.name]==sha(p)
        assert read(p)["passage"]==sha(f) and read(p)["data"]==sha(paths(tag)[2])
        r=ledger(kind,v,h,load(f),y0,price)
        records.append(r)
        print(tag,kind,rule,m,flush=True)
    out=tape(tag,kind)
    save(out,**{k:np.stack([r[k]for r in records])for k in records[0]})
    write(out.with_suffix(".json"),dict(lock=sha(LOCK),source=source(),cost=sha(out),tasks=JOBS))


def report():
    totals,primary,extra,guard,details,requests=[[]for k in TABLES]
    inputs={}
    worst=0.
    for tag in LOOP:
        for kind in KINDS:
            f=tape(tag,kind)
            r=f.with_suffix(".json")
            assert read(r)==dict(lock=sha(LOCK),source=source(),cost=sha(f),tasks=[list(q)for q in JOBS])
            inputs[f.stem]=sha(r)
            a=load(f)
            cond={}
            pair=lambda x:x.reshape(-1,2).mean(1)
            hit=lambda x:x.reshape(-1,2).any(1)
            for j,(rule,m)in enumerate(JOBS):
                d=a["total"][j]
                err=abs(d-a["marginal"][j].sum(1)).max()
                worst=max(worst,err)
                changed=a["changed"][j]
                burden=(d[:,1:]>sim.EPS).any(1)
                harmed=d[:,0]< -sim.EPS
                known=checks.reduction(d,changed)
                record=dict(gain_mrad=pair(d[:,0]),eligible_mrad=pair(np.where(burden,0.,d[:,0])),
                     trigger=hit(changed).astype(float),violate=hit(burden).astype(float),harm=hit(harmed).astype(float))
                for key in METRICS:
                    np.testing.assert_array_equal(known[key],record[key])
                cond[rule,m]=record
                n=len(record["gain_mrad"])
                assert n==512
                tag0=dict(group=tag,profile=kind,rule=rule,model=m,parents=n)
                changed_n=int(hit(changed).sum())
                conditional=int(hit(changed&burden).sum())
                gain=record["gain_mrad"]
                totals.append(dict(**tag0,**{k:record[k].mean()for k in METRICS},actual_triggers=changed_n,
                      bad_triggers=conditional,rate=conditional/changed_n if changed_n else "",
                      arms=int(changed.sum()),bad_arms=int((changed&burden).sum()),
                      harm_and_active=int(hit(changed&harmed).sum()),excess01=known["excess01"].mean(),
                      any_failure=int(hit(harmed|burden).sum()),tail_mrad=np.sort(gain)[:26].mean(),
                      worst_mrad=gain.min(),strict_gain_mrad=np.where(hit(burden),0.,gain).mean(),
                      baseline_mrad=a["baseline"][j,:,0].mean(),**dict(zip(sim.COST_NAMES[1:],d[:,1:].mean(0)))))
                for i,key in enumerate(sim.COST_NAMES[1:],1):
                    details.append(dict(**tag0,cost=key,mean=d[:,i].mean(),peak=d[:,i].max(),
                        count=int(hit(d[:,i]>sim.EPS).sum()),changed=int(hit((d[:,i]>sim.EPS)&changed).sum()),
                        count01=int(hit(d[:,i]>.01).sum())))
                for k,tick in enumerate(ORDERS):
                    b=a["marginal"][j,:,k]
                    moved=a["first"][j,:,k]>=0
                    requests.append(dict(**tag0,request=tick,arms=len(moved),chosen=int((a["choice"][j,:,k]>0).sum()),
                       changes=int(moved.sum()),bad=int((moved&(b[:,1:]>sim.EPS).any(1)).sum()),
                       harmed=int((moved&(b[:,0]<-sim.EPS)).sum()),gain_mrad=b[:,0].mean()))
            for rule,m in JOBS:
                if m=="memory":
                    continue
                table,family=(guard,480)if rule=="guard"else (extra,240)if m in (*ctrl.pred.OLD,"hot")else (primary,400)
                for key in METRICS:
                    lhs,rhs=cond[rule,"memory"][key],cond[rule,m][key]
                    sign=-1 if key in ("violate","harm")else 1
                    diff=(lhs-rhs)*sign
                    q=t.ppf(1.-.025/family,n-1)
                    mean=diff.mean()
                    w=q*np.linalg.norm(diff-mean)/np.sqrt(n*(n-1))
                    row=ctrl.audit.compare(tag,kind,rule,m,key,cond[rule,"memory"],cond[rule,m],family)
                    np.testing.assert_allclose([row["benefit"],row["low"],row["high"]],
                                        [mean,mean-w,mean+w],atol=1.e-10,rtol=0.)
                    row["memory"]=row.pop("drive")
                    table.append(row)
    assert worst<1.e-9
    values=totals,primary,extra,guard,details,requests
    assert list(map(len,values))==[256,400,240,480,3072,1024]
    hashes={}
    for name,rows in zip(TABLES,values,strict=True):
        f=S/(name+".csv")
        sim.export(f,rows)
        hashes[f.name]=sha(f)
    write(S/"control_result.json",dict(arms=262144,requests=1048576,parents=2048,comparisons=1120,
         max_sum_gap=worst,tables=hashes,lock=sha(LOCK),sheets=inputs,source=source()))
    print("verified",len(totals),worst,flush=True)


def graph():
    g={}
    common=(*mq.SOURCES,"memory_data38.py","memory_train38.py","memory_predict38.py","program_predict38.py",
            "program_control38.py","program_replay38.py","program_score38.py","latent_planner38.py",
            "latent_swap38.py","latent_risk_fit38.py","planner38.py","direction38.py","closed38.py",
            "control_audit38.py")
    add(g,"mm_policy_check",["memory_control38.py","pilot"],["memory/results/control_pilot.json"],
         ["mm_ak","mm_measures"],cpu=2,gpu=6400,ram=5400,sources=common)
    outputs=[]
    for rule,m in JOBS:
        key=f"mm_policy_{rule}_{m}"
        files=[str(ctrl.path(rule,m,tag,k).with_suffix("."+s).relative_to(D))
                 for tag in LOOP for k in KINDS for s in ("npz","json")]
        add(g,key,["memory_control38.py",rule,m],[*files,str(ctrl.stamp(rule,m).relative_to(D))],
            ["mm_policy_check"],cpu=2,gpu=6500,ram=5100,disk=120,sources=common)
        outputs.append(key)
    add(g,"mm_control_lock",["memory_control38.py","lock"],["memory/control/locked.json"],outputs,
            cpu=1,ram=4200,sources=common)
    refs=(*common,"memory_control38.py")
    replay=[]
    for tag in LOOP:
        for kind in KINDS:
            key=f"mm_ledger_{tag}_{kind}"
            files=[str(tape(tag,kind).with_suffix("."+s).relative_to(D))for s in ("npz","json")]
            add(g,key,["memory_replay38.py",tag,kind],files,["mm_control_lock"],
                       cpu=3,ram=3500,disk=80,sources=refs)
            replay.append(key)
    add(g,"mm_control_totals",["memory_replay38.py","report"],
        ["memory/results/"+k+".csv"for k in TABLES]+["memory/results/control_result.json"],replay,
        cpu=2,ram=4100,disk=14,sources=refs)
    earlier={**read(DOC/"memory_training.json"),**read(DOC/"memory_forecast.json")}
    print(len(g),test({**earlier,**g})-test(earlier))
    write(DOC/"memory_control.json",g)


if __name__=="__main__":
    a=sys.argv[1]
    if a=="graph":
        graph()
    elif a=="report":
        report()
    else:
        steps(*sys.argv[1:])
