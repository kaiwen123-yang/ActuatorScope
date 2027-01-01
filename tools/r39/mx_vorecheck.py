"""Cross-fit prediction-only guards on the two recorded trajectories. Never use one system on both sides."""
from mx_flow import TOP,DIR,Task,result,verify
from mx_vcbase import POP,tag
from mx_vfpaired import SET
from qx_stats import export
from pathlib import Path
import numpy as np,os,json
def plan():
    files=("mx_vfpaired.py","mx_vcbase.py","qx_stats.py",TOP/"experiments/r39/vo_recheck.md",
         DIR/"vfpaired/summary/done.json",*(DIR/"vfpaired"/tag(r,i)/"done.json"for r,i in POP))
    return {"summary":Task("mx_vorecheck.py",files=files)}
def grade(out):
    hist=[];ids=[]
    for j,(r,i) in enumerate(POP):
        p=verify(DIR/"vfpaired"/tag(r,i))
        if not (p/"trial.npz").exists():continue
        with np.load(p/"trial.npz")as d:hist.append(dict(d));ids.extend([j]*len(d["actual"]))
    x={k:np.concatenate([v[k]for v in hist])for k in hist[0]}
    ids=np.array(ids);assert len(ids)==833
    pred=x["pred"][...,6:];true=x["actual"][:,1,6:]-x["actual"][:,0,6:]
    base=x["actual"][:,0,6:];b=x["pair"][:,:,0,6:].mean(1)
    nominal=pred[:,SET.index("mean")];size=.0005+.001*abs(b)
    err=((true-nominal)/size).max(-1);bound=np.zeros(len(ids));conv=[]
    for r in range(2):
        test=ids//72==r
        keys=np.unique(ids[(~test)&(ids%4<2)])
        assert np.intersect1d(keys,ids[test]).size==0 and (keys%4<2).all()
        sample=sorted(float(err[ids==i].max())for i in keys)
        index=int(np.ceil((len(keys)+1)*.90))-1
        assert 0<=index<len(sample)
        q=max(sample[index],0.)
        bound[test]=q
        conv.append(dict(root=POP[r*72][0],calibration=len(keys),rank=index+1,correction=q))
    flags={k:(pred[:,SET.index(k)]<=1.e-7).all(1)for k in ("mean","physical","gru","single")}
    flags["cross"]=flags["physical"]&flags["gru"]&flags["single"]
    flags["calibrated"]=(nominal+bound[:,None]*size<=1.e-7).all(1)
    flags["abstain"]=np.zeros(len(ids),bool)
    gain=1000*(x["actual"][:,0,1]-x["actual"][:,1,1])
    risk=[];scale=[];coverage=[]
    for g,h in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        keys=np.unique(ids[h]);p=ids[h]
        avg=lambda z:float(np.mean([z[h][p==j].mean()for j in keys]))
        coverage.append(dict(group=g,n=len(keys),pairs=int(h.sum()),complete=int(sum((err[ids==j]<=bound[ids==j]).all()for j in keys)),
             actual=float(np.mean(err[h]<=bound[h]))))
        for level in (0.,.001,.01,.05):
            t=(true>1.e-7+base*level).any(-1)
            scale.append(dict(group=g,level=level,n=len(keys),pairs=int(h.sum()),increased=int(t[h].sum()),
                    parent_count=len(set(ids[h&t])),rate=avg(t)))
        for name,ok in flags.items():
            t=(true>1.e-7).any(-1);q=(true>1.e-7+.05*base).any(-1)
            risk.append(dict(group=g,rule=name,n=len(keys),pairs=int(h.sum()),accept=int((ok&h).sum()),
                increased=int((t&h&ok).sum()),high=int((q&h&ok).sum()),rejected_safe=int((~t&h&~ok).sum()),
                slide_suffix_mN=avg(ok*gain),full_pair_force=int(((x["actual"][:,1,:2]<x["actual"][:,0,:2]-1.e-7).all(1)&h&ok).sum())))
    for f,t in (("guard",risk),("levels",scale),("margin",conv),("coverage",coverage)):export(out/(f+".csv"),t)
    result(dict(pairs=len(ids),systems=len(set(ids)),changed=int(flags["cross"].sum())))
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
