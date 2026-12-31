"""Held development performance: separate gradient scale, angle, time selection, and signed trajectory changes."""
from zt_quality import *
from pathlib import Path
import os,sys
GF=QF+("mx_ztgrade.py",)+tuple(DIR/"ztfit"/name(k,j)/"done.json"for k in VARIANTS for j in SEEDS)
def time_rows(split,k,q,y):
    frame=y["derivative"].transpose(0,1,2,4,5,3)
    p=q["W"][:,:,None]
    assert frame.shape[:2]==p.shape[:2]and p.shape[-3:]==frame.shape[-3:]
    rows=[]
    for group,index in (("all",np.arange(len(p))),("new",np.flatnonzero(np.arange(len(p))%4>=2))):
        if split!="dev"and group!="all":continue
        out={}
        for code,s in (("dF_N",0),("dI_A",slice(3,9)),("dT_Nm",slice(9,15)),
                        ("dU_mrad",slice(43,49)),("peak_I_A",slice(31,37)),("peak_T_Nm",slice(37,43))):
            d=(p[index,...,s,:]-frame[index,...,s,:]).astype(float)
            d*=EPS*(1000. if code.endswith("mrad")else 1.)
            # Signed half difference of opposing perturbations at the registered amplitude.
            out[code]=np.sqrt(mean_axes(d*d)).mean()
            q1=d[:,1]-d[:,0]
            out["cross_"+code]=np.sqrt(mean_axes(q1*q1)).mean()
        rows.append(dict(part=split,group=group,method=k,n=len(index),**out))
    return rows
def grade(k,out):
    setup(52311);m=load(k,"cuda");rows=[]
    for split in ("cal","dev"):
        x,t=timed_trace(split,frame=k=="frame")
        q=predict(encode(x),m,"cuda",True)
        rows.extend(time_rows(split,k,q,t))
        del q["W"]
        np.savez(out/(split+".npz"),**q)
    export(out/"temporal.csv",rows);result(dict(name=k,rows=len(rows)))
def aggregate(out):
    summary=[];counts=[];pairs=[];train=[];temporal=[]
    import csv
    for k in VARIANTS:
        for j in SEEDS:
            train.append(json.loads((verify(DIR/"ztfit"/name(k,j))/"result.json").read_text()))
    for split in ("cal","dev"):
        x,t=timed_trace(split)
        a=natural(x);b=natural(x,3);m={"physics":a,"tangent":b}
        temporal.extend(time_rows(split,"physics",dict(W=x["W"]),t))
        for k in VARIANTS:
            m[k]=dict(np.load(dep(k)/(split+".npz")))
        r,c,u=evaluate(split,m,t)
        summary+=r;counts+=c;pairs+=u
    for k in VARIANTS:
        with (dep(k)/"temporal.csv").open()as h:temporal.extend(list(csv.DictReader(h)))
    for key,rows in (("quality",summary),("alignment",counts),("pairs",pairs),("training",train),("temporal",temporal)):
        export(out/(key+".csv"),rows)
    result(dict(cal=72,dev=96,models=len(train),steps=sum(z["steps"] for z in train),rows=len(summary)))
def plan():
    src=GF+inputs_for("cal")+inputs_for("dev")
    jobs={k:Task("mx_ztgrade.py",(k,),files=src,gpu=9000)for k in VARIANTS}
    jobs["summary"]=Task("mx_ztgrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":aggregate(out)
    else:grade(sys.argv[1],out)
