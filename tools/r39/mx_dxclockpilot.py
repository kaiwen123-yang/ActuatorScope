"""Paced host bench. Single request flow, one slow state and one control decision per trial."""
import json
from mx_dxguard import *
from mx_flow import statcpu
TP=4015131
NC=64
OPTIONS=("serial","latest","lead13","lead12")
SETUPS=((14,2),(14,1),(13,1),(12,1))
EXTRAS=GF+("mx_dxguard.py","mx_dxguard2.py",DIR/"dxguard2/weights/done.json")

def bench(out):
    W=dict(np.load(verify(DIR/"dxguard2/weights")/"paired.npz"))
    measure=[]
    warmup()
    seq=np.random.default_rng(TP)
    with ThreadPoolExecutor(4)as pool:
        # Warm code and BLAS, but compute geometry and issue-specific templates for each new trial.
        d=prefix9(TP+1,0,"play",0)[0]
        for early,sub in SETUPS:
            measure_rate((d["q"],*blueprint(TP+1,0),0),d["obs"],"paired",W,pool,early,sub,pace=False)
        for i in range(NC):
            probe=(i//4)%2
            d=prefix9(TP,i,EVAL_SHAPES[i%4],probe)[0]
            known0=(d["q"],*blueprint(TP,i),probe)
            data=[None]*len(OPTIONS)
            for j in seq.permutation(len(OPTIONS)):
                early,sub=SETUPS[j]
                a,b=statcpu()
                row,got=measure_rate(known0,d["obs"],"paired",W,(pool if j else None),early,sub,pace=True)
                c,t=statcpu()
                compare_packets(got,d)
                data[j]=dict(**row,load=(c-a)*1e-6/(t-b))
            measure.append(pack(data))
            plant.robot.cache_clear()
            if i%4==3:print(i,[int(x["late"])for x in data],flush=True)
    value=pack(measure)
    assert np.isfinite(value["ms"]).all()and value["ms"].shape==(NC,4,7)
    save(out/"timing.npz",**value)
    result(dict(first=0,n=NC,requested=NC*len(OPTIONS),preparatory_samples=9,clock_ms=50))

def score_time(first,out):
    with np.load(dep("bench")/"timing.npz")as f:
        x=f["action"][first:first+8]
        actual0=f["actual"][first:first+8]
    outcomes=[]
    for i in range(first,first+8):
        ctx=prefix9(TP,i,EVAL_SHAPES[i%4],(i//4)%2)
        outcomes.append(response_views(*ctx,np.vstack((EMPTY[None],x[i-first],actual0[i-first]))))
        plant.robot.cache_clear()
    save(out/"real.npz",real=np.stack(outcomes))
    result(dict(n=8,first=first))

def overview(out):
    with np.load(dep("bench")/"timing.npz")as f:data=dict(f)
    x=np.concatenate([np.load(dep(f"s{i}")/"real.npz")["real"]for i in range(0,NC,8)])
    rows=[];cost=[]
    for j,kind in enumerate(OPTIONS):
        t=data["ms"][:,j]
        for k,name in enumerate(("before","450","500","550","600","650","700","max_online")):
            v=t[:,k]if k<7 else t[:,1:].max(1)
            rows.append(dict(policy=kind,stage=name,n=NC,p50=np.median(v),p95=np.quantile(v,.95),
                             p99=np.quantile(v,.99),worst=v.max(),over50=int(sum(v>50))if k else "na"))
        measures={}
        for control,key in ((1+j,"ideal"),(1+j+len(OPTIONS),"paced")):
            diff=x[:,:,control]-x[:,:,0]
            ok=admissible(diff).all(1)
            changed=(abs(diff)>1e-12).any((1,2,3))
            harm=(diff[...,1:]>EPS).any((1,2,3))
            measures.update({key+"_n":int(changed.sum()),key+"_joint":int(ok.sum()),key+"_harm":int(harm.sum()),
                             key+"_tail_mm":float(-diff[:,:,2,0].mean())})
        cost.append(dict(policy=kind,parents=NC,load_mean=data["load"][:,j].mean(),
                         fallback=int(data["late"][:,j].sum()),**measures))
    export(out/"ticks.csv",rows)
    export(out/"consequence.csv",cost)
    result(dict(seed=TP,parents=NC,versions=OPTIONS,excluded="sensor transport and low-level communication",
                cadence_ms=50,method="paired",training_seed=40401))
def plan():
    verify(DIR/"dxguard2/weights")
    jobs={"bench":Task("mx_dxclockpilot.py",("bench",),files=EXTRAS,cpu=5)}
    for i in range(0,NC,8):jobs[f"s{i}"]=Task("mx_dxclockpilot.py",(i,),("bench",))
    jobs["summary"]=Task("mx_dxclockpilot.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    a=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if a=="bench":bench(out)
    elif a=="summary":overview(out)
    else:score_time(int(a),out)
