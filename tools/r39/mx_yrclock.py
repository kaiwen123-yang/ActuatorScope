"""Only replace the repeated active-prefix calculations. Replay the same workload, no frozen-control timing."""
from mx_yrspeed import S
from mx_ymclock import (DIR,verify,Task,Path,result,export,free_gpu,cases,baseline,offline,joint_contact,now,ThreadPoolExecutor,
               sw_sample,machines,tag,asset,dest,np,os,json)
from yr_fast import identity,kernel
import csv
CHOICES={"Q":("coarse","hybrid"),"K":("three",)}
def panel():
    return [(g,r,i,[str(m)for m in order if m in CHOICES[g]])for g,r,i,order in cases()]
def plan():
    f=list(S)+["mx_yrclock.py","mx_ymclock.py","mx_yqexec.py","mx_ykexec.py",DIR/"yrspeed/summary/done.json"]
    for g,r,i,_ in panel():
        if g=="K":f.extend(DIR/m/tag(r,i)/"done.json"for m in ("ykbase","ykplan","ykexec"))
        else:f.extend((asset(r,i),dest(r,i)/"done.json",DIR/"yqexec"/tag(r,i)/"done.json"))
    return {"clock":Task("mx_yrclock.py",files=tuple(f),cpu=21,gpu=11500)}
def run(out):
    start=now();banks=machines(("three",));kernel();load=now()-start
    rows=[];warm=[];wires=[];flags=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(18)as pool:
        for r,i in ((4280031,20),(4280032,28)):
            s=sw_sample(r,i)
            for k in ("three","coarse","hybrid"):
                v,*_=identity(s,r,i,banks,k,worker,pool,False);warm.append(v)
        for pos,(g,r,i,order)in enumerate(panel()):
            s=sw_sample(r,i)
            for method in order:
                v,a,y,u,miss=identity(s,r,i,banks,method,worker,pool,True)
                base,planned,whole=baseline(g,r,i,method)
                nominal=offline(r,i,method)
                z=joint_contact(y,base)
                err=float(abs(a-nominal).max()*1.e6)if v["ready"]and not v["misses"]else ""
                rows.append(dict(panel=g,seq=pos,**v,action_umrad=err,task=int(z["task"]),joint=int(z["joint"]),high=int(z["over5"]),
                   reference=int(joint_contact(planned,base)["joint"]),all12=whole,gain_mN=float(base[1]-y[1])*1000.))
                wires.append(u);flags.append(miss)
            print(pos,g,r,i,round(now()-start,2),flush=True)
    with open(verify(DIR/"ymclock/clock")/"dispatch.csv")as f:old={(r["r"],r["i"],r["method"]):r for r in csv.DictReader(f)}
    summary=[]
    for g,modes in CHOICES.items():
        for k in modes:
            z=[x for x in rows if x["panel"]==g and x["method"]==k]
            earlier=[old[str(a["r"]),str(a["i"]),k]for a in z]
            a=np.array([float(v["plan_ms"])for v in earlier]);b=np.array([v["plan_ms"]for v in z])
            prev=np.array([int(v["ready"])for v in earlier]);cur=np.array([v["ready"]for v in z])
            summary.append(dict(panel=g,method=k,n=len(z),previous=int(prev.sum()),ready=int(cur.sum()),
                   used=sum(q["used"]for q in z),gained=int((cur>prev).sum()),lost=int((cur<prev).sum()),
                   before_median=np.median(a),after_median=np.median(b),saved=np.median(a-b),before95=np.quantile(a,.95),
                   after95=np.quantile(b,.95),max_ms=b.max(),fails=sum(q["misses"]for q in z),
                   previous_full=sum(int(q["joint"])for q in earlier),full=sum(q["joint"]for q in z),
                   high=sum(q["high"]for q in z),both=sum(q["all12"]*q["joint"]for q in z)))
    export(out/"systems.csv",summary);export(out/"warm.csv",warm);export(out/"dispatch.csv",rows)
    np.savez(out/"control.npz",wire=wires,miss=flags)
    assert len(rows)==160
    result(dict(n=len(rows),active=sum(q["ready"]for q in rows),ticks=64*len(rows),lost=int(np.sum(flags)),
            error=max(q["score_gap"]for q in rows),wire=max(q["wire_gap"]for q in rows),load=load,elapsed=now()-start))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
