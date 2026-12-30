"""One timed stream. Score realized commands and non-timed baselines, keeping late packets and abstentions."""
from nr_live import *
N_C=72
SEED_C=TIME_ROOT
POOL=20
from dx_duet import pack,save
from mx_flow import dep,result,Task,verify_graph
from base39 import export
from pathlib import Path
from scipy.stats import t as student
import json,sys,os
BATCH=4
REFS=("nr_timed","revised_stay","original_stay","original_stack","gru_stack","local_stack")
def clocked(out):
    m=load_control(["fuse"]);w=models_live();buf=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(POOL)as pool:
        worker.submit(int,0).result();list(pool.map(int,range(POOL)))
        # Warm the CPU inference and delayed solver with a disjoint pilot.
        pilot=sw_sample(SEED_C,77)
        warm=episode(pilot,m,w,SEED_C,77,method="nr")
        fallback=episode(pilot,m,w,SEED_C,77,method="nr",replay=(np.zeros(64,bool),False))
        plain=episode(pilot,m,w,SEED_C,77)
        np.testing.assert_array_equal(fallback["cmd"],plain["cmd"])
        np.testing.assert_array_equal(warm["cmd"][:25],plain["cmd"][:25])
        for i in range(N_C):
            s=sw_sample(SEED_C,i)
            z=episode(s,m,w,SEED_C,i,method="nr",async_pair=(worker,pool))
            np.testing.assert_array_equal(z["ms"][:,0]>50,z["mask"])
            buf.append(z);plant.robot.cache_clear()
            if (i+1)%BATCH==0:
                a=pack(buf);buf=[]
                save(out/("t%d.npz"%(i+1-BATCH)),**a)
                print(i+1,a["mask"].sum(),a["flags"][:,2:4].sum(0),a["flags"][:,5].max(),flush=True)
    result(dict(n=N_C,seed=SEED_C,period_ms=50,guard_ms=25,workers=POOL))
def rerun(i,out):
    d=dict(np.load(dep("timed")/f"t{i}.npz"));m=load_control(("fuse","local","gru"));w=models_live()
    rows=[];gaps=[];flips=0
    for j in range(BATCH):
        k=i+j;s=sw_sample(SEED_C,k);q=[]
        for sub in (2,4):
            a=episode(s,m,w,SEED_C,k,sub=sub,method="nr",replay=(d["mask"][j],d["flags"][j,2]))
            base=episode(s,m,w,SEED_C,k,sub=sub)
            if not d["mask"][j,:25].any():np.testing.assert_array_equal(a["cmd"][:25],base["cmd"][:25])
            if sub==2:
                gap=max(float(abs(a[p]-d[p][j]).max())for p in ("y","cmd","bank"))
                assert gap<1.e-7,gap
                gaps.append(gap)
            else:flips+=int(a["flags"][1]!=d["flags"][j,1])
            x=[a["y"],base["y"]]
            for role,style in (("fuse","stay"),("fuse","stack"),("gru","stack"),("local","stack")):
                x.append(run_stream(s,m,role,style,SEED_C,k,sub=sub,replay=(np.zeros(64,bool),True))["y"])
            q.append(x)
        rows.append(q);plant.robot.cache_clear()
    save(out/"scores.npz",y=np.array(rows))
    result(dict(first=i,gap=max(gaps),flips=flips))
def close(out):
    start=range(0,N_C,BATCH)
    d=[dict(np.load(dep("timed")/f"t{i}.npz"))for i in start]
    cat=lambda k:np.concatenate([z[k]for z in d])
    checks=[json.loads((dep("r"+str(i))/"result.json").read_text())for i in start]
    y=np.concatenate([np.load(dep("r"+str(i))/"scores.npz")["y"]for i in start])
    assert y.shape==(N_C,2,len(REFS),41)and np.isfinite(y).all()
    z=cat("flags");ms=cat("ms");late=cat("mask")
    clean=~late.any(1);applied=z[:,3].astype(bool)
    table=[];rows=[];tests=[];pairs=[]
    for key,v in (("elapsed",ms[...,0]),("wake",ms[...,1]),("wait",ms[:,24,2]),
                  ("readout",ms[:,24,3]),("plan",z[:,5]),("setup",cat("setup"))):
        table.append(dict(section=key,n=int(v.size),median_ms=np.median(v),p95_ms=np.quantile(v,.95),
            p99_ms=np.quantile(v,.99),maximum_ms=v.max(),over50=int((v>50).sum()),over275=int((v>275).sum())))
    for j,k in enumerate(REFS):
        ref=y[:,:,j];a=y[:,:,0];flags=joint_contact(a[...,:40],ref[...,:40])
        count={u:int(v.any(1).sum())if u in ("burden","over5")else int(v.all(1).sum())for u,v in flags.items()}
        wins=flags["joint"].all(1)&clean&applied
        rows.append(dict(reference=k,n=len(a),**count,timely_task=int((flags["task"].all(1)&clean&applied).sum()),
            timely_joint=int(wins.sum()),large=int((wins&((a-ref)[...,1]<-.01).all(1)).sum()),
            instant_N=ref[...,40].mean(),full_N=ref[...,0].mean(),slide_N=ref[...,1].mean(),xy_mm=ref[...,3].mean(),
            peak_N=ref[...,4].mean()))
        if j:
            for col,name in ((40,"instant_N"),(0,"full_N"),(1,"slide_N"),(3,"xy_mm"),(4,"peak_N")):
                tests.append((dict(reference=k,metric=name),(a-ref)[...,col].mean(1)))
    for r,d0 in tests:
        h=student.ppf(1.-.025/len(tests),len(d0)-1)*d0.std(ddof=1)/np.sqrt(len(d0))
        pairs.append(dict(**r,n=len(d0),delta=d0.mean(),lo=d0.mean()-h,hi=d0.mean()+h,lower=int((d0<0).sum())))
    for k,a in (("times",table),("results",rows),("pairs",pairs)):export(out/(k+".csv"),a)
    result(dict(seed=SEED_C,n=N_C,packets=int(late.size),late=int(late.sum()),on_time=int(clean.sum()),
         accepted=int(z[:,2].sum()),applied=int(applied.sum()),aborted=int(z[:,4].sum()),
         choices=[int((z[:,1]==k).sum())for k in range(-1,5)],max_gap=max(v["gap"]for v in checks),
         density_difference=sum(v["flips"]for v in checks),tests=len(tests)))
def compare():
    setup(45100)
    compared=0;prefix=0;replayed=0;ready=0
    w=weights(0,True)
    for i in range(0,N_C,BATCH):
        d=dict(np.load(dep("timed")/f"t{i}.npz"))
        for j in range(BATCH):
            p=verify(DIR/"nrtrial"/job(SEED_C,i+j,"d"))
            with np.load(p/"legal.npz")as f:
                g={k:f[k][0,0][None]for k in f.files if k not in ("cmd","early_a","early_h")}
            h=int(g["hyp"][0])
            with np.load(verify(DIR/"nrtrial"/job(SEED_C,i+j,"t"))/"truth.npz")as f:v=f["y"][0,0,0,0]
            mask=d["mask"][j];selected=bool(d["flags"][j,2]);ready+=int(selected)
            if not mask[:20].any():
                prefix+=1
                np.testing.assert_allclose(d["bank"][j,h],g["moves"][0,list(SLOTS)],atol=1.e-9,rtol=0.)
            g["gain"][:,[1,2,7,8,9]]=0.
            k=int(route(g,w,True)[0])
            if not mask[:25].any()and selected:
                assert SLOTS[int(d["flags"][j,1])]==k;compared+=1
            if not mask.any():
                np.testing.assert_allclose(d["y"][j],v[k if selected else 0],atol=1.e-7,rtol=0.);replayed+=1
    result(dict(n=N_C,prefix=prefix,choices=compared,outcomes=replayed,ready=ready,slots=SLOTS))
def plan():
    for k in ("nrtrial","nrresult","nrcause","nrconfirm"):verify_graph(k,True)
    jobs={"timed":Task("mx_nrclock.py",("timed",),files=LIVE_SRC+(DIR/"nrtrial/summary/done.json",DIR/"nrconfirm/summary/done.json"),cpu=POOL+2)}
    for i in range(0,N_C,BATCH):jobs[f"r{i}"]=Task("mx_nrclock.py",(i,),("timed",))
    jobs["compare"]=Task("mx_nrclock.py",("compare",),("timed",))
    jobs["summary"]=Task("mx_nrclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    with deployment():
        if key=="timed":clocked(out)
        elif key=="compare":compare()
        elif key=="summary":close(out)
        else:rerun(int(key),out)
