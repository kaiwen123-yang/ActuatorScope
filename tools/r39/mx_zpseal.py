"""Recover only training stress rows exceeding the original 5 mrad action bound.
The original failed graph, its valid signed rows and all failure logs must remain intact."""
from pathlib import Path
import os,sys,json
import numpy as np
from mx_flow import Task,DIR,result,dep,summary,digest,verify
from mx_zpdata import idx,batches,N,SPLIT,score
from zp_move import (ZP_FILES,TAPS,models,ensemble,collect,sw_sample,load_control,weigh,plant,
                     record,physics,learned,pool,forecast,feasible)
BEFORE=DIR/"zpdata"
AFTER=DIR/"zpseal"
KEYS=tuple(key for split in SPLIT for key in batches(split))
SF=ZP_FILES+("mx_zpdata.py","mx_zpseal.py")
def failed():
    s=summary(BEFORE)
    assert s["state"]in ("failed","complete")and not s["running"]
    return set(s["failed"])
def path(k):
    missing=failed()
    assert k in KEYS or k.startswith("p")and k[1:]in KEYS
    return (AFTER if k.removeprefix("p")in missing else BEFORE)/k
def sources(split):
    return tuple(path(a+k)/"done.json"for k in batches(split)for a in ("p",""))
def patch(split,j,out):
    k=split+str(j);r=SPLIT[split][0]
    d=dict(np.load(verify(BEFORE/("p"+k))/"legal.npz"))
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint");reader=models("tangent")
    peaks=abs(d["move"]).max((-1,-2))
    chosen=np.argwhere(peaks>.005001);assert len(chosen)>0 and (chosen[:,2]>=10).all()
    for h,arm,t in chosen:
        i=idx(split,j+h);s=sw_sample(r,i)
        a,v=collect(s,m,w,r,i,TAPS[arm])
        np.testing.assert_array_equal(d["cmd"][h,arm],v["cmd"])
        pack=record(a,v,nets);b,G=physics(pack)
        lift,_,_=learned(pack[0],pack[1],b[0],G,reader)
        ratio=.005/peaks[h,arm,t];u=d["move"][h,arm,t][None]*ratio
        q=forecast(b,lift,u,pack[2],*pool(b,u))
        assert abs(q["base"]-d["base"][h,arm]).max()<1.e-8
        for field in ("move","delta","zero","trace","corrected"):d[field][h,arm,t]=q[field][0]
        d["angles"][h,arm,t]*=ratio
        d["valid"][h,arm,t]=feasible(q["delta"][0].max(0))
        plant.robot.cache_clear()
    assert abs(d["move"]).max()<=.005001
    np.savez(out/"legal.npz",**d)
    result(dict(part=split,j=j,nonzero=int((d["score"]>0).sum()),valid=int(d["valid"].sum()),
                 changed=chosen.tolist(),largest=float(peaks.max())))
def audit():
    info={};fix=failed()
    assert fix.issubset(KEYS)
    recover=[]
    for z,(r,n)in SPLIT.items():
        actions=[];outcomes=[]
        for k in batches(z):
            pr=path("p"+k);ex=path(k)
            a=verify(pr);b=verify(ex)
            assert json.loads((ex/"done.json").read_text())["deps"]=={"p"+k:digest(pr/"done.json")}
            peak=abs(np.load(a/"legal.npz")["move"]).max()
            assert peak<=.005001
            actions.append(json.loads((a/"result.json").read_text()))
            outcomes.append(json.loads((b/"result.json").read_text()))
            if k in fix:recover.append(dict(key=k,positions=actions[-1]["changed"],old=actions[-1]["largest"],new=peak))
        i=sum([a["parents"]for a in outcomes],[])
        assert i==[idx(z,j)for j in range(n)]
        info[z]=dict(n=n,root=r,drivers=np.bincount(np.array(i)%4,minlength=4).tolist(),
           calls=sum(a["calls"]for a in outcomes),valid=sum(a["valid"]for a in actions),
           nonzero=sum(a["nonzero"]for a in actions),logical=52*n)
    result(dict(merges=recover,groups=info))
def plan():
    s=summary(BEFORE);fix=failed();assert fix.issubset(KEYS)
    assert s["blocked"]==(["summary"]if fix else [])
    src=json.loads((BEFORE/"manifest.json").read_text())
    assert all(digest(Path(f))==v for f,v in src["inputs"].items())
    jobs={};refs=[BEFORE/"state.json",BEFORE/"manifest.json"]
    for split,(_,n)in SPLIT.items():
        for j in range(0,n,N):
            k=split+str(j)
            refs.append(BEFORE/("p"+k)/"done.json")
            if k not in fix:
                refs.append(BEFORE/k/"done.json");continue
            fn=BEFORE/k/"run001/log"
            assert "abs(move).max()<=.005001" in fn.read_text()and "AssertionError"in fn.read_text()
            refs.extend([fn,fn.parent/"exit.json"])
            jobs["p"+k]=Task("mx_zpseal.py",("patch",split,j),files=SF)
            jobs[k]=Task("mx_zpseal.py",("execute",split,j),("p"+k,))
    jobs["summary"]=Task("mx_zpseal.py",("audit",),tuple(jobs),files=tuple(refs)+SF)
    return jobs
if __name__=="__main__":
    cmd=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if cmd=="audit":audit()
    else:dict(patch=patch,execute=score)[cmd](sys.argv[2],int(sys.argv[3]),out)
