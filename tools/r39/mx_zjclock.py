"""Software clock for the three-process preview and the full later fallback.
Do not exclude misses. Inspect the original 24 and two witnesses separately from the fresh 24."""
import csv,json,os,sys,numpy as np
from pathlib import Path
from mx_flow import DIR,Task,verify,result,free_gpu
from mx_zjswitch import JROOT,CASES,NAMES,ALL,tag,export,sw_sample
from zk_io import plant
from mx_zgclock import panels
from mx_zetrial import ARMS
from zj_stream import run,Pool,TIMING,ThreadPoolExecutor,initialize,episode,wrap,joint_contact
SEED=58327
def cases():
    rng=np.random.default_rng(SEED)
    base=[(r,i,"old"if g=="panel"else "witness","pre1")for (r,i,g),_ in panels()]
    fixed=[(r,int(i),"fresh","gate65")for r in JROOT for k in range(4)
           for i in rng.choice(np.arange(k,72,4),3,replace=False)]
    extra=[]
    for r,i in CASES:
        if (r,i,"fresh","gate65")in fixed:continue
        f=np.load(verify(DIR/"zjswitch"/tag(r,i))/"policy.npz")
        if f["gain"][0,f["choice"][0]]>.01:extra.append((r,i,"eligible","gate65"))
    all_cases=base+fixed+extra
    return [all_cases[i]for i in rng.permutation(len(all_cases))]
def reference(r,i,mode):
    k=tag(r,i)
    if mode=="pre1":
        label=ALL.index(mode);a=np.load(verify(DIR/"zipre"/k)/"moves.npz")
        early=a["u"][0,label-7];late=None
        choice=int(a["choice"][0])
        v=np.load(verify(DIR/"zipre"/("s"+k))/"scores.npz")["y"]
    else:
        a=np.load(verify(DIR/"zjswitch"/k)/"policy.npz")
        label=NAMES.index(mode);early=a["moves"][0,NAMES.index("early_only")]
        late=a["moves"][0,NAMES.index("shrink65")];choice=int(a["choice"][0])
        v=np.load(verify(DIR/"zjswitch"/("test"+k))/"actual.npz")["y"]
    y=v[:,:,label];b=v[:,:,0]
    score=joint_contact(y,b)["joint"]
    return early,late,choice,b[0,0],score.all(),(score&((b[:,:,1]-y[:,:,1])>.01)).all()
def evaluate(out,pilot=False):
    bundle=initialize();m,w=bundle[:2]
    records=[];check=[];cold=[]
    keys=cases()if not pilot else [(4160032,34,"witness","pre1"),(JROOT[0],0,"fresh","gate65")]
    with Pool()as work,ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(21)as pool:
        warm=sw_sample(4130011,0)
        for _ in range(2):
            stats,*unused=run(warm,4130011,0,bundle,"gate65",work,worker,pool,False)
            cold.append([stats["candidate_ms"],stats["tail_ms"],stats["backup_total_ms"]])
        for r,i,group,mode in keys:
            s=sw_sample(r,i);ear,late,choice,b,full,large=reference(r,i,mode)
            mem=free_gpu()
            info,y,z,cmd,early_plan,bak=run(s,r,i,bundle,mode,work,worker,pool,not pilot)
            if not info["misses"]:
                back=episode(s,m,w,r,i,info["tap"],wrap(z))
                check.append(max(abs(cmd-back["cmd"]).max(),abs(back["y"]-y).max()))
                assert info["choice"]==choice
            good=bool(info["active"]and not info["misses"])
            flags=joint_contact(y,b)
            gain=float(b[1]-y[1])
            matched=good and bool(flags["joint"])
            rows=dict(root=r,i=i,panel=group,free_mb=mem,**info,
                 task=int(good and flags["task"]),joint=int(matched),large=int(matched and gain>.01),
                 over5=int(flags["over5"]),slide_N=gain,cpu12=int(full),cpu_large=int(large),
                 retained=int(matched and full),early_change=float(abs(early_plan-ear).max()),
                 late_change=float(abs(bak-late).max())if late is not None else 0.)
            records.append(rows)
            print("tested",r,i,len(records),info["selected"],round(info["tail_ms"],2),flush=True)
            if pilot:print(rows)
            plant.robot.cache_clear()
    assert max(check,default=0.)<1.e-7
    if pilot:return
    export(out/"monitor.csv",records)
    rows=[]
    for g in ("old","witness","fresh","eligible"):
        group=[a for a in records if a["panel"]==g]
        if not group:continue
        col=lambda k:np.array([v[k]for v in group])
        rows.append(dict(group=g,n=len(group),ticks=64*len(group),
               **{k:int(col(k).sum())for k in ("early_ready","late_required","late_ready","active","misses","task",
                    "joint","large","over5","cpu12","cpu_large","retained")},
               early_use=int((col("selected")==1).sum()),late_use=int((col("selected")==5).sum()),
               candidate_p50=np.median(col("candidate_ms")),candidate_p95=np.quantile(col("candidate_ms"),.95),
               tail_p50=np.median(col("tail_ms")),tail_p95=np.quantile(col("tail_ms"),.95),
               backup_p50=np.median(col("backup_total_ms")),backup_p95=np.quantile(col("backup_total_ms"),.95),
               max_tick=col("tick_ms").max(),early_above_urad=int((col("early_change")>1.e-6).sum()),
               late_above_urad=int((col("late_change")>1.e-6).sum())))
    export(out/"timing.csv",rows)
    result(dict(seed=SEED,records=len(records),matched=len(check),gap=float(max(check,default=0.)),cold_ms=cold))
def plan():
    req=[]
    for r,i,g,mode in cases():
        sub,ref=("zipre","s")if mode=="pre1"else("zjswitch","test")
        req.extend([DIR/sub/(p+tag(r,i))/"done.json"for p in ("",ref)])
    req.extend(DIR/"zjswitch"/tag(r,i)/"done.json"for r,i in CASES)
    f=TIMING+("zj_stream.py","mx_zgclock.py","mx_zghold.py","mx_ziclock.py",DIR/"zjswitch/summary/done.json",
              DIR/"ziclock/time/done.json",*req)
    return {"bench":Task("mx_zjclock.py",files=f,gpu=13000)}
if __name__=="__main__":
    if sys.argv[1:]==["check"]:evaluate(None,True)
    else:evaluate(Path(os.environ["MX_OUT"]))
