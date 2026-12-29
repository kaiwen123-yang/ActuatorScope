"""Cross both B implementations with real paced C deadlines on the same independent parents."""
from dx_jointclock import *
from mx_flow import statcpu
from scipy.stats import t as student
import json
JT_SEED=4015801
JT_N=128
J_POL=("physics","neural","split_physics","split","multi","last")
J_ENV=("steady","drop","rise")
J_LAW=EVAL_SHAPES[:4]
def select_env(i):
    # All profiles identical through the last packet. Only the execution stage receives this schedule.
    g=np.random.default_rng([JT_SEED,i,821])
    t=int(g.integers(810,946))
    return ((2401,1.),(t,g.uniform(.70,.89)),(t,g.uniform(1.11,1.26)))

def clock_test(out):
    weights=deployed_weights()
    rng=np.random.default_rng(JT_SEED)
    runs=[]
    warmup();jump_fn()
    with ThreadPoolExecutor(8)as pool:
        d=prefix9(JT_SEED+1,0,"play",0)[0]
        for mode in J_POL:
            joint_tick((d["q"],*blueprint(JT_SEED+1,0),0),d["obs"],mode,weights,pool,False)
        for i in range(JT_N):
            d=prefix9(JT_SEED,i,J_LAW[i%4],0)[0]
            know=(d["q"],*blueprint(JT_SEED,i),0)
            batch=[None]*len(J_POL)
            for ix in rng.permutation(len(J_POL)):
                x,t0=statcpu()
                trial,got=joint_tick(know,d["obs"],J_POL[ix],weights,pool)
                y,t1=statcpu()
                compare_packets(got,d)
                batch[ix]=dict(**trial,load=(y-x)*1.e-6/(t1-t0))
            runs.append(pack(batch))
            if i%4==3:print(i,[int(d["late"]) for d in batch],flush=True)
            if i%8==7:save(out/f"case{i-7}.npz",**pack(runs[-8:]))
            plant.robot.cache_clear()
    metrics=pack(runs)
    assert metrics["ms"].shape==(JT_N,len(J_POL),7)
    assert np.array_equal(metrics["late"],metrics["ms"][:,:,1:].max(2)>50.)
    result(dict(n=JT_N,seed=JT_SEED,methods=J_POL,actual_requests=JT_N*len(J_POL),threads=8))

def execute_clock(first,out):
    with np.load(dep("clock")/f"case{first}.npz")as f:v=dict(f)
    scores0=[]
    for i in range(first,first+8):
        a=np.concatenate([EMPTY[None],v["action"][i-first],v["issued"][i-first]])
        c=prefix9(JT_SEED,i,J_LAW[i%4],0)
        for t,r in select_env(i):
            d,sim,s,past,e,noiseq=c
            law=e.copy();law[max(0,t-CUT):,14]=r
            score0=response_views(d,sim,s,past,law,noiseq,a)
            scores0.append(score0)
        plant.robot.cache_clear()
    w=np.stack(scores0).reshape(8,3,2,1+2*len(J_POL),4,25)
    assert np.isfinite(w).all()
    save(out/"executed.npz",y=w)
    result(dict(first=first,n=8))

def finish(out):
    files=[dict(np.load(dep("clock")/f"case{i}.npz"))for i in range(0,JT_N,8)]
    timing={k:np.concatenate([v[k]for v in files])for k in files[0]}
    data=np.concatenate([np.load(dep(f"e{i}")/"executed.npz")["y"]for i in range(0,JT_N,8)])
    names=[f"{label}_{policy}"for label in ("ideal","paced")for policy in J_POL]
    rows=[];clock0=[]
    for j,g in enumerate(("all",)+J_LAW):
        keep=np.ones(JT_N,dtype=bool)if j==0 else np.arange(JT_N)%4==j-1
        rows.extend(dict(initial=g,**r)for r in scores(data[keep],names,J_ENV))
    for j,policy in enumerate(J_POL):
        x=timing["ms"][:,j]
        for k,slot in enumerate(("setup","450","500","550","600","650","700","slowest")):
            v=x[:,k]if k<7 else x[:,1:].max(1)
            clock0.append(dict(method=policy,slot=slot,n=len(v),p50=np.median(v),p95=np.quantile(v,.95),
                p99=np.quantile(v,.99),worst=v.max(),late=int(sum(v>50.))if k else "na",
                load=timing["load"][:,j].mean()))
    export(out/"control.csv",rows);export(out/"timing.csv",clock0)
    delta=data-data[:,:,:,:1]
    ok=admissible(delta).all(2)
    harm=(delta[...,1:]>EPS).any((2,4,5))
    for j in range(len(J_POL)):
        ix=j+1+len(J_POL)
        flags=timing["late"][:,j]
        assert not (ok[flags,:,ix].any()or harm[flags,:,ix].any())
    contrasts=(("neural","physics"),("split","split_physics"),("split","neural"),("multi","split"),("neural","last"))
    pairs=[]
    count=len(contrasts)*3*2*2
    for off,tag in ((1,"ideal"),(1+len(J_POL),"paced")):
        for a,b in contrasts:
            ia=off+J_POL.index(a);ib=off+J_POL.index(b)
            for j,g in enumerate(J_ENV):
                for q,z in (("pass",ok),("harm",harm)):
                    diff=z[:,j,ia].astype(float)-z[:,j,ib]
                    sd=student.ppf(1.-.025/count,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
                    pairs.append(dict(boundary=tag,method=a,versus=b,environment=g,metric=q,n=JT_N,mean=diff.mean(),
                            lo=diff.mean()-sd,hi=diff.mean()+sd,plus=int(sum(diff>0)),minus=int(sum(diff<0))))
    export(out/"pairs.csv",pairs)
    result(dict(n=JT_N,seed=JT_SEED,programs=J_LAW,environments=J_ENV,methods=J_POL,pairs=count,
                window_ms=50,training_seed=40401,actual_commands="software reference table only"))

def plan():
    verify_graph("dxshift",True)
    jobs={"clock":Task("mx_dxjointclock.py",("clock",),files=JCF+(DIR/"dxshift/summary/done.json",),cpu=9)}
    for i in range(0,JT_N,8):jobs[f"e{i}"]=Task("mx_dxjointclock.py",(i,),("clock",))
    jobs["summary"]=Task("mx_dxjointclock.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="clock":clock_test(out)
    elif key=="summary":finish(out)
    else:execute_clock(int(key),out)
