"""Balanced within-parent comparisons plus disjoint training banks for joint prediction."""
from mx_policy import *
from mx_flow import result,dep
import itertools as it
import json
import csv

TASKS=tuple(GROUPS)
# q,i are 20 Hz endpoint observations. u[t] applies AFTER observation t.
# Velocities, transmitted moments, sub-step extrema and external forces are teacher-only.
KEEP=("q","i","u","vel","tau","tip","f","ext","peak","request","force_peak","goal","note","clip")

def grid(task):
    if task=="brake":
        return it.product((.2,.4,.6),(350,600),(0.,),(False,))
    if task=="lift":
        return it.product((.2,.4,.6),("same","lower"),(1100.,2400.),(False,True))
    if task=="pad":
        return it.product((.2,.4,.6),("handover","carry"),(600.,900.,1200.),(False,True))
    if task=="pull":
        return it.product((0.,),("drop","normal"),(750.,1250.),(False,True))
    raise ValueError(task)

def parent(seed,i):
    q,_,d=plant.sample(seed,i)
    return q,d,(-1.)**i

def launch(task,seed,i,out,sub=2):
    q,d,sign=parent(seed,i)
    rows=[];bank={k:[] for k in KEEP};prefix={}
    for mass,case,k,sensor in grid(task):
        tr=schedule(task,q,d,mass,case,k,sign)
        for kind in GROUPS[task]:
            a,data=record(tr,controller(tr,kind,sensor),sub=sub,save_full=True)
            metrics=score(tr,a,data)
            if task=="lift":assert metrics["balance_N"]<1.e-8
            # Suffixes differ in physical boundary conditions only after a common past.
            if task!="brake":
                cut={"pad":2400,"lift":1600,"pull":2700}[task]
                key=(mass,k,sensor,kind)
                if key not in prefix:
                    prefix[key]=[a[:cut].copy(),data["u"][:cut//50].copy()]
                else:
                    z,u=prefix.pop(key)
                    np.testing.assert_array_equal(z,a[:cut])
                    np.testing.assert_array_equal(u,data["u"][:cut//50])
            for key in KEEP:bank[key].append(data[key])
            rows.append(dict(parent=i,seed=seed,mode="sensor" if sensor else "joint",
                             policy=kind,index=len(rows),**metrics))
    assert not prefix
    export(out/f"p{i}.csv",rows)
    save(out/f"p{i}.npz",**{k:np.stack(a) for k,a in bank.items()})
    print(task,i,len(rows),flush=True)
    return len(rows)

def make_train(seed,i,out):
    """Training roots independent of control comparisons. Balanced tasks, no force sensor."""
    q,d,sign=parent(seed,i)
    rng=np.random.default_rng([seed,i,51])
    trace={}
    for task in TASKS:
        bank={k:[] for k in KEEP}
        for j in range(6):
            mass,case,k,_=list(grid(task))[rng.integers(0,len(list(grid(task))))]
            if task!="pull":mass=rng.uniform(.12,.66)
            if task in ("pad","lift","pull"):k*=rng.uniform(.87,1.13)
            tr=schedule(task,q,d,mass,case,k,sign if j<3 else -sign)
            methods=[m for m in GROUPS[task] if m not in ("preview","calibrated")]
            policy=controller(tr,methods[j%len(methods)],False,rate=rng.uniform(.2,.95))
            data=record(tr,policy)
            for key in KEEP:bank[key].append(data[key])
        for key in KEEP:
            trace[task+"_"+key]=np.array(bank[key],dtype=np.float32)
    save(out/f"train{i}.npz",**trace)
    return len(TASKS)*6

def summary():
    counts={};parents={};jobs=json.loads(os.environ["MX_DEPS"])
    for job in jobs:
        a=json.loads((dep(job)/"result.json").read_text())
        label=job.split("_")[0]
        n=a.get("count",a.get("rows",0))
        assert n>0
        counts[label]=counts.get(label,0)+n
        parents[label]=parents.get(label,0)+a["n"]
    print(counts,parents)
    result(dict(records=counts,parents=parents,units="axis: policy rows; others: complete trajectories"))

if __name__=="__main__":
    import sys
    if sys.argv[1]=="summary":summary()
    else:
        task,seed,start,end=sys.argv[1:5]
        seed,start,end=map(int,(seed,start,end))
        out=Path(os.environ["MX_OUT"])
        counts=[]
        for i in range(start,end):
            if task=="train":counts.append(make_train(seed,i,out))
            else:counts.append(launch(task,seed,i,out))
        result(dict(task=task,seed=seed,start=start,n=end-start,count=sum(counts)))
