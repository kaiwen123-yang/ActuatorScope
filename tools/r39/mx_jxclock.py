"""Single-stream 20 Hz test. The worker has no access to the simulated plant.
A delayed control slot is not a wall-clock timeout on the experiment.
"""
from jx_episode import *
from pathlib import Path
import json,sys,os
from mx_flow import result,Task,dep,verify_graph
from dx_contactctl import joint_contact
from dx_servo import preference
from dx_duet import save,pack
from base39 import export
from scipy.stats import t as student

N=72
BLOCK=4
ROLES_C=("local","gru","fuse")
PAIR_C=((6,0),(6,1),(6,2),(6,3),(6,4),(6,5),(3,2),(1,0),(5,4),(4,2),(4,0))

def pilot_c(models):
    sample=sw_sample(JS_PACE-2,23)
    clear=np.zeros(64,bool);gaps=[]
    for name in ROLES_C:
        a=run_stream(sample,models,name,"stay",JS_PACE-2,23,replay=(clear,False))
        b=run_stream(sample,models,name,"stack",JS_PACE-2,23,replay=(clear,False))
        np.testing.assert_array_equal(a["cmd"],b["cmd"])
        s=run_stream(sample,models,name,"stack",JS_PACE-2,23,replay=(clear,True),keep=True)
        np.testing.assert_array_equal(a["cmd"][:25],s["cmd"][:25])
        c=run_stream(sample,models,name,"stay",JS_PACE-2,23,replay=(clear,True),fixed=s["selected"])
        gaps.append(float(abs(s["cmd"]-c["cmd"]).max()))
        bad=run_stream(sample,models,name,"stack",JS_PACE-2,23,replay=(np.arange(64)==18,True))
        assert not bad["decision"][3]and not bad["decision"][5]
    assert max(gaps)<1.e-10
    return dict(nonreturn=3,earlier_miss=3,replay=max(gaps))

def paced(out):
    models=load_control(ROLES_C);tests=pilot_c(models)
    rng=np.random.default_rng([JS_PACE,19]);chunk=[]
    with ThreadPoolExecutor(1)as w,ThreadPoolExecutor(3)as p:
        w.submit(int,0).result();list(p.map(int,range(3)))
        for i in range(N):
            sample=sw_sample(JS_PACE,i)
            group=[None]*len(J_CYCLES)
            for m in rng.permutation(len(group)):
                a=run_stream(sample,models,*J_CYCLES[m],JS_PACE,i,worker=w,pool=p)
                np.testing.assert_array_equal(a["ms"][:,0]>50.,a["mask"])
                group[m]=a
            chunk.append(pack(group));plant.robot.cache_clear()
            if (i+1)%BLOCK==0:
                values=pack(chunk);chunk=[]
                save(out/f"c{i+1-BLOCK}.npz",**values)
                print(i+1,values["mask"].sum((0,2)),values["decision"][:,:,5].sum(0).astype(int),flush=True)
    result(dict(root=JS_PACE,n=N,arms=J_CYCLE_NAMES,pilot=tests))

def recheck(first,out):
    data=dict(np.load(dep("timed")/f"c{first}.npz"));models=load_control(ROLES_C)
    trials=[];gaps=[];diff=0
    for j in range(BLOCK):
        i=first+j;sample=sw_sample(JS_PACE,i);group=[]
        for k,arm in enumerate(J_CYCLES):
            m=data["mask"][j,k];ready=bool(data["decision"][j,k,2])
            q=[];clean=[]
            for sub in (2,4):
                a=run_stream(sample,models,*arm,JS_PACE,i,sub=sub,replay=(m,ready))
                if sub==2:
                    err=max(abs(a["cmd"]-data["cmd"][j,k]).max(),abs(a["y"]-data["y"][j,k]).max())
                    assert err<1.e-7,err
                    gaps.append(err);applied=a["decision"][5]
                else:diff+=int(applied!=a["decision"][5])
                q.append(a["y"])
                if m.any()or(arm[1]!="stay"and not ready):
                    a=run_stream(sample,models,*arm,JS_PACE,i,sub=sub,replay=(np.zeros(64,bool),True))
                clean.append(a["y"])
            group.append([q,clean])
        trials.append(group);plant.robot.cache_clear()
    v=np.array(trials);assert np.isfinite(v).all()
    save(out/"y.npz",y=v)
    result(dict(first=first,max_error=float(max(gaps)),disagree=diff))

def review(out):
    start=range(0,N,BLOCK)
    p=[dict(np.load(dep("timed")/f"c{i}.npz"))for i in start]
    q=[json.loads((dep(f"v{i}")/"result.json").read_text())for i in start]
    join=lambda key:np.concatenate([r[key]for r in p])
    clocks=join("ms");late=join("mask");op=join("decision");prep=join("setup")
    truth=np.array([latent(JS_PACE,i)[0]for i in range(N)])
    y=np.concatenate([np.load(dep(f"v{i}")/"y.npz")["y"]for i in start])
    assert y.shape==(N,len(J_CYCLES),2,2,41)
    counts=[];times=[];rows=[];tests=[];pairs=[];status=[]
    for j,k in enumerate(J_CYCLE_NAMES):
        z=op[:,j];ok=~late[:,j].any(1);scheduled=J_CYCLES[j][1]!="stay"
        good=ok&z[:,5].astype(bool)if scheduled else ok
        correct=truth==z[:,6]
        counts.append(dict(method=k,n=N,packets=N*64,late=int(late[:,j].sum()),complete=int(ok.sum()),
              correct=int(correct.sum()),false_alarm=int((~correct&(truth==0)).sum()),
              available=int(z[:,2].sum()),accepted=int(z[:,3].sum()),nonzero=int(z[:,4].sum()),
              applied=int(z[:,5].sum()),cancelled=int(z[:,8].sum())))
        series=[(a,clocks[:,j,:,b])for b,a in enumerate(ELAPSED)]
        series.extend([("history",prep[:,j]),("at950",clocks[:,j,19,3]),("at1200",clocks[:,j,24,3])])
        if scheduled:series+=[("from_cut",z[:,0]),("solver",z[:,1])]
        for kind,d in series:
            times.append(dict(method=k,segment=kind,n=int(d.size),median_ms=np.median(d),p95_ms=np.quantile(d,.95),
               p99_ms=np.quantile(d,.99),maximum_ms=d.max(),over50=int((d>50.).sum()),over300=int((d>300.).sum())))
        for t,mode in enumerate(("timed","unpaced")):
            for b in (0,1,2,3,4,5):
                v=y[:,j,t];base=y[:,b,t];gap=v-base
                flags=joint_contact(v[...,:40],base[...,:40])
                cnt={a:int(l.any(1).sum())if a in ("over5","burden")else int(l.all(1).sum())for a,l in flags.items()}
                passes=flags["joint"].all(1);task=flags["task"].all(1)
                both=good&~late[:,b].any(1)if t==0 else np.ones(N,bool)
                rows.append(dict(mode=mode,method=k,reference=J_CYCLE_NAMES[b],n=N,**cnt,
                     timely_task=int((both&task).sum())if t==0 else "",timely_joint=int((both&passes).sum())if t==0 else "",
                     large=int((both&passes&(gap[...,1]<-.01).all(1)).sum()),force_N=v[...,0].mean(),slide_N=v[...,1].mean(),
                     xy_mm=v[...,3].mean(),peak_N=v[...,4].mean(),instant_N=v[...,40].mean(),
                     cost=preference(v[...,:40]).mean(),max_A=gap[...,28:34].max(),max_Nm=gap[...,34:40].max()))
                if not t and b==4:status.append(np.column_stack((ok,correct,task&both,passes&both,flags["burden"].any(1))).astype(float))
    for a,b in PAIR_C:
        desc=dict(method=J_CYCLE_NAMES[a],reference=J_CYCLE_NAMES[b])
        for j,label in enumerate(("complete","correct","task_vs_fuse_stay","joint_vs_fuse_stay","burden_vs_fuse_stay")):
            tests.append((dict(**desc,metric=label),(status[a]-status[b])[:,j]))
        for t,mode in enumerate(("timed","unpaced")):
            for i,metric in ((0,"force_N"),(1,"slide_N"),(3,"position_mm"),(4,"peak_N"),(40,"instant_N")):
                tests.append((dict(**desc,metric=mode+"_"+metric),(y[:,a,t,:,i]-y[:,b,t,:,i]).mean(1)))
    for row,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**row,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int((d<0).sum())))
    for k,values in (("counts",counts),("times",times),("results",rows),("pairs",pairs)):export(out/(k+".csv"),values)
    result(dict(n=N,seed=JS_PACE,tests=len(tests),modes=J_CYCLE_NAMES,period_ms=50,guard_ms=2,
           packets=int(late.size),missed=int(late.sum()),maximum_gap=max(t["max_error"]for t in q),
           different_edits=sum(t["disagree"]for t in q),pilot=json.loads((dep("timed")/"result.json").read_text())["pilot"]))

def plan():
    verify_graph("jxcal2",True)
    jobs={"timed":Task("mx_jxclock.py",("timed",),files=ENV_FILES,cpu=5)}
    for i in range(0,N,BLOCK):jobs[f"v{i}"]=Task("mx_jxclock.py",(i,),("timed",))
    jobs["summary"]=Task("mx_jxclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":review(out)
    elif k=="timed":paced(out)
    else:recheck(int(k),out)
