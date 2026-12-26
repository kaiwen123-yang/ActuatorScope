"""Recompute only the pre-registered comparisons affected by the common-prefix precision defect."""
import sys
import csv
import numpy as np
from core38 import read,write,load,sha,signed
import closed38 as sim
from after38 import wait_stage,run
import same_prefix38 as fix
from same_prefix38 import ROOT,STAGE,DATA,FAMILIES,lockfile,replay
import control_audit38 as check
import memory_replay38 as mledger

METRICS=replay.METRICS


def rows(f):
    with f.open()as st:
        return list(csv.DictReader(st))


def output(group,what):
    return ROOT/("prefix_"+group.lower()+"_"+what+".csv")


def source(group):
    return {**fix.signature(),**signed(__file__,check.__file__,mledger.__file__)}


def checked_original(group,model,tag,kind):
    stage=STAGE[group]
    head=read(stage.LOCK)
    assert head["source"]==stage.source()
    if group=="U":
        return replay.read_cell("direction",model,tag,kind,head)
    b=stage.stamp("direction",model)
    assert sha(b)==head["files"][b.name]
    q=stage.path("direction",model,tag,kind)
    stamp=q.with_suffix(".json")
    assert read(b)["files"][stamp.name]==sha(stamp)and read(stamp)["passage"]==sha(q)
    return load(q)


def checked_new(group,model,tag,kind,locks):
    q=fix.path(group,model,tag,kind)
    stamp=q.with_suffix(".json")
    assert sha(stamp)==locks["files"][stamp.name]
    assert read(stamp)==dict(version=fix.recipe(group,model),sha=sha(q))
    return load(q)


def recalculate(group):
    data=DATA[group]
    root=STAGE[group]
    ref="drive"if group=="U"else "memory"
    locked=read(lockfile(group))
    assert locked["source"]==fix.signature()and len(locked["files"])==16*len(FAMILIES[group])
    counts=[]
    comparison=[]
    conditions=[]
    budgets=[]
    checks=[]
    overall={}
    for name in FAMILIES[group]:
        tab="control_old"if name=="T_neural"else "sample"
        stem="program_"if group=="U"else "memory_"
        f=data.S/(stem+tab+".csv")
        ctrl=read(data.S/"control_result.json")
        assert sha(f)==ctrl["tables" if group=="M"else "scores"][f.name]
        overall[name]={(q["group"],q["profile"],q["metric"]):q for q in rows(f)if q["reference"]==name
                       and q["rule"]=="direction"}
        assert len(overall[name])==80
    for tag in data.LOOP:
        visible,gold=data.data(tag),data.data(tag,True)
        for j,kind in enumerate(data.KINDS):
            v,h=[fix.u.pred.profile(a,j)for a in (visible,gold)]
            y0,base=replay.baseline(kind,v,h)
            ledger=replay.read_ledger(tag,kind)if group=="U"else None
            if group=="M":
                p=mledger.tape(tag,kind)
                meta=read(p.with_suffix(".json"))
                assert meta["lock"]==sha(root.LOCK)and meta["cost"]==sha(p)
                ledger=load(p)
            pos=root.JOBS.index(("direction",ref))
            main=check.reduction(ledger["total"][pos],ledger["changed"][pos])
            for m in FAMILIES[group]:
                before=checked_original(group,m,tag,kind)
                after=checked_new(group,m,tag,kind,locked)
                position=root.JOBS.index(("direction",m))
                old=check.reduction(ledger["total"][position],ledger["changed"][position])
                fresh=replay.ledger(kind,v,h,after,y0,base)
                updated=check.reduction(fresh["total"],fresh["changed"])
                np.testing.assert_array_equal(before["trace"][:,0],after["trace"][:,0])
                eq=before["trace"][:,:,0]==after["trace"][:,:,0]
                ab=np.abs(before["trace"][:,:,0]-after["trace"][:,:,0])
                prefix=np.logical_and.accumulate(eq,axis=1)
                same=np.column_stack((np.ones(len(prefix),bool),prefix[:,3],prefix[:,7],prefix[:,11]))
                affected=before["decision"][:,:,0]!=after["decision"][:,:,0]
                raw=(before["allowed"]!=after["allowed"])
                inc=np.abs(before["plans"]-after["plans"]).max(-1)
                flags=np.any(raw,axis=2)
                oldpeak=before["forecast"][...,1:].max(-1)
                take=np.arange(len(oldpeak))[:,None]
                request=np.arange(4)[None]
                newidx=after["decision"][:,:,0].astype(int)
                column=(take,request,newidx)
                initial_change=affected[:,0]
                newly=(~before["allowed"][column])&(newidx!=0)
                close=(oldpeak[column]>1.e-7)&(oldpeak[column]<=1.e-6)
                hit=lambda b:b.reshape(-1,2).any(1)
                counts.append(dict(group=tag,profile=kind,method=m,arms=len(ab),requests=same.size,
                    changed_requests=int(affected.sum()),same_history=int(same.sum()),
                    same_history_mask_change=int((flags&same).sum()),
                    same_history_choice=int((affected&same).sum()),same_history_newly=int((affected&same&newly).sum()),
                    near_original_tolerance=int((affected&same&newly&close).sum()),
                    first_mask=int(flags[:,0].sum()),first_choice=int(initial_change.sum()),
                    changed_arms=int((ab.max(1)>sim.EPS).sum()),changed_parents=int(hit(ab.max(1)>sim.EPS).sum()),
                    command_max_rad=ab.max(),same_history_schedule_max=inc[same].max()))
                delta=fresh["total"]
                trigger=fresh["changed"]
                burden=(delta[:,1:]>sim.EPS).any(1)
                n=int(hit(trigger).sum())
                bad=int(hit(trigger&burden).sum())
                g=updated["gain_mrad"]
                conditions.append(dict(group=tag,profile=kind,method=m,parents=512,
                      **{k:updated[k].mean() for k in METRICS},actual_triggers=n,bad_triggers=bad,rate=bad/n if n else "",
                      budget_accepted_mrad=np.where(hit(burden),0.,g).mean(),worst_mrad=g.min(),tail_mrad=np.sort(g)[:26].mean(),
                      original_gain=old["gain_mrad"].mean(),original_eligible=old["eligible_mrad"].mean(),
                      original_burden=old["violate"].mean(),original_harm=old["harm"].mean()))
                for i,label in enumerate(sim.COST_NAMES[1:],1):
                    v0=delta[:,i]
                    budgets.append(dict(group=tag,profile=kind,method=m,cost=label,mean=v0.mean(),
                                  count=int(hit(v0>sim.EPS).sum()),max_increase=v0.max()))
                family=(320 if m=="T_neural"else 800)if group=="U"else 400
                for k in METRICS:
                    org=overall[m][tag,kind,k]
                    assert int(org["family"])==family
                    repeat=replay.compare(tag,kind,"direction",m,k,main,old,family)
                    current=replay.compare(tag,kind,"direction",m,k,main,updated,family)
                    for key in ("benefit","low","high","positive","negative"):
                        np.testing.assert_allclose(float(org[key]),repeat[key],atol=1.e-10,rtol=0.)
                    if group=="M":
                        current["memory"]=current.pop("drive")
                    current.update(previous=repeat["benefit"],prior_positive=repeat["positive"],prior_negative=repeat["negative"])
                    comparison.append(current)
                checks.append(float(np.max(abs(fresh["marginal"].sum(1)-fresh["total"]))))
            print(group,tag,kind,len(conditions),flush=True)
    assert max(checks)<1.e-9 and len(comparison)==80*len(FAMILIES[group])
    hashes={}
    for key,values in zip(("difference","corrected","cost","paired"),(counts,conditions,budgets,comparison),strict=True):
        f=output(group,key)
        sim.export(f,values)
        hashes[f.name]=sha(f)
    meta=dict(replay=sha(lockfile(group)),earlier=sha(root.LOCK),max_gap=max(checks),counts=len(counts),
             source=source(group),output=hashes,comparisons=len(comparison),parents=2048)
    write(ROOT/f"prefix_{group.lower()}_receipt.json",meta)


if __name__=="__main__":
    group=sys.argv[1]
    if len(sys.argv)>2:
        wait_stage(sys.argv[2])
        if group=="M":
            run("same_prefix38.py",group)
    recalculate(group)
