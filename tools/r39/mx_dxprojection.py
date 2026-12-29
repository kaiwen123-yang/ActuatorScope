"""Repeat timing with the projection solver, retaining LP and cyclic controls.

A fixed-size family is randomized within each fresh parent. Forecasting, substeps, arrival
cadence, nonlinear screening and all deadline consequences are shared identically.
"""
import json
from scipy.stats import t as student
import dx_jointclock as common_clock
from dx_project import *
from mx_flow import statcpu
from mx_dxjointclock import J_LAW,J_ENV
E_SEED=4015901
REPS=96
POLICIES_Q=("lp_neural","qp_neural","lp_split","qp_split","qp_multi","qp_split_physics")
SFILES=PROJFILES+("mx_dxjointclock.py",DIR/"dxjointclock/summary/done.json")
DEFAULT=common_clock.reduce_scenarios

def fast_reduce(futures):
    return active_solve([s.result()for s in futures])

def verify_solver(i):
    # Independent calibration cases. CPU time only, not an online performance claim.
    d=prefix9(4015900,i,J_LAW[i%4],0)[0]
    geo=Geometry(d["q"]);co=compile_geo(d)
    hard=i%2==1
    z,m=decide(compact(filter_bank(d,co,geo,hard)),"hard")
    spec=history_state(d,geo,co,z,m,hard)
    cases=[world_jump(d,co,spec,p,1)for p in FAMILY1]
    project_fn();active_fn()
    rows=[]
    for count in (1,4):
        worlds=cases[:count]
        for name,op in (("lp",lambda x:joint_direction(x,basis("hinge"))),("cyclic",proximity),("active",active_solve)):
            mark=time.thread_time()
            v,margin=op(worlds)
            duration=time.thread_time()-mark
            assert np.all(np.isfinite(v))and margin>=0. and np.max(abs(v))<=1.+1.e-9
            # Extract coordinates from cardinal rows, independently recalculate the full primal slack.
            theta=v[[0,1,2,3,6,13,16,19]].ravel()
            np.testing.assert_allclose(v,basis("hinge")@theta.reshape(8,6),atol=1.e-9)
            slack=min(float((w["b"]-w["A"]@theta).min())for w in worlds)
            assert slack>=margin-1.e-6,(name,slack,margin)
            rows.append([i,count,name,margin,duration*1000.])
    return rows

def timed(out):
    W=deployed_weights()
    rnd=np.random.default_rng(E_SEED)
    warmup();jump_fn();active_fn()
    with ThreadPoolExecutor(8)as pool:
        d=prefix9(E_SEED+1,0,"play",0)[0]
        for mode in POLICIES_Q:
            tag,k=mode.split("_",1)
            common_clock.reduce_scenarios=DEFAULT if tag=="lp"else fast_reduce
            joint_tick((d["q"],*blueprint(E_SEED+1,0),0),d["obs"],k,W,pool,False)
        part=[]
        for i in range(REPS):
            raw=prefix9(E_SEED,i,J_LAW[i%4],0)[0]
            args=(raw["q"],*blueprint(E_SEED,i),0)
            case=[None]*len(POLICIES_Q)
            for j in rnd.permutation(len(POLICIES_Q)):
                tag,k=POLICIES_Q[j].split("_",1)
                common_clock.reduce_scenarios=DEFAULT if tag=="lp"else fast_reduce
                a,s0=statcpu()
                z,d=joint_tick(args,raw["obs"],k,W,pool)
                b,s1=statcpu()
                compare_packets(d,raw)
                case[j]=dict(**z,load=(b-a)*1.e-6/(s1-s0))
            v=pack(case)
            assert np.array_equal(v["late"],v["ms"][:,1:].max(1)>50.)
            part.append(v)
            if i%8==7:
                print(i,pack(part)["late"].sum(0),flush=True)
                save(out/f"p{i-7}.npz",**pack(part));part=[]
            plant.robot.cache_clear()
    assert not part
    result(dict(seed=E_SEED,n=REPS,methods=POLICIES_Q,requests=REPS*len(POLICIES_Q)))

def execute(first,out):
    with np.load(dep("clock")/f"p{first}.npz")as h:data=dict(h)
    records=[]
    for i in range(first,first+8):
        g=np.random.default_rng([E_SEED,i,821])
        onset=int(g.integers(810,946))
        d,o,s,past,e,eta=prefix9(E_SEED,i,J_LAW[i%4],0)
        acts=np.vstack([EMPTY[None],data["action"][i-first],data["issued"][i-first]])
        for ratio in (1.,g.uniform(.70,.89),g.uniform(1.11,1.26)):
            env=e.copy();env[onset-CUT:,14]=ratio
            records.append(response_views(d,o,s,past,env,eta,acts))
        plant.robot.cache_clear()
    z=np.stack(records).reshape(8,len(J_ENV),2,len(acts),4,25)
    save(out/"outcomes.npz",scores=z)
    result(dict(first=first,n=8))

def finish(out):
    starts=list(range(0,REPS,8))
    files=[dict(np.load(dep("clock")/f"p{i}.npz"))for i in starts]
    data={k:np.concatenate([f[k]for f in files])for k in files[0]}
    y=np.concatenate([np.load(dep(f"e{i}")/"outcomes.npz")["scores"]for i in starts])
    ticks=[]
    for j,k in enumerate(POLICIES_Q):
        ms=data["ms"][:,j]
        for i,slot in enumerate(("setup","450","500","550","600","650","700","slowest","direction_ready")):
            t=ms[:,i]if i<7 else ms[:,1:].max(1)if i==7 else data["ready_ms"][:,j]
            ticks.append(dict(method=k,slot=slot,n=REPS,median=np.median(t),p95=np.quantile(t,.95),
               p99=np.quantile(t,.99),worst=t.max(),late="na"if not i else int(np.sum(t>50.)),
               cores=data["load"][:,j].mean()))
    export(out/"timing.csv",ticks)
    controls=[f"{label}_{q}"for label in ("ideal","paced")for q in POLICIES_Q]
    rows=scores(y,controls,J_ENV)
    export(out/"consequences.csv",rows)
    raw=[r for i in range(0,32,4)for r in json.loads((dep(f"t{i}")/"result.json").read_text())["cases"]]
    samples=[]
    for reps in (1,4):
        for k in ("lp","cyclic","active"):
            sample=np.array([[z[3],z[4]]for z in raw if z[1]==reps and z[2]==k])
            samples.append(dict(cases=reps,method=k,n=len(sample),found=int((sample[:,0]>1.e-8).sum()),
                                median= np.median(sample[:,0]),cpu_ms=np.median(sample[:,1]),p95_ms=np.quantile(sample[:,1],.95)))
    export(out/"projection.csv",samples)
    pairs=[];count=3*2*3*2
    delta=y-y[:,:,:,:1]
    for i,cond in enumerate(J_ENV):
        for p,mode in enumerate(("ideal","paced")):
            for x,w in ((1,0),(3,2),(3,5)):
                a,b=[1+j+len(POLICIES_Q)*p for j in (x,w)]
                for metric,m in (("pass",admissible(delta).all(2)),("burden",(delta[...,1:]>EPS).any((2,4,5)))):
                    v=m[:,i,a].astype(float)-m[:,i,b]
                    s=student.ppf(1.-.025/count,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
                    pairs.append(dict(environment=cond,boundary=mode,method=POLICIES_Q[x],base=POLICIES_Q[w],
                         name=metric,n=len(v),mean=v.mean(),lo=v.mean()-s,hi=v.mean()+s,plus=int(sum(v>0)),minus=int(sum(v<0))))
    assert len(pairs)==count
    export(out/"pairs.csv",pairs)
    result(dict(seed=E_SEED,n=REPS,methods=POLICIES_Q,paired=count,checks=32))

def plan():
    verify_graph("dxjointclock",True)
    jobs={f"t{i}":Task("mx_dxprojection.py",("test",i),files=SFILES)for i in range(0,32,4)}
    jobs["clock"]=Task("mx_dxprojection.py",("clock",),tuple(jobs),cpu=9)
    for i in range(0,REPS,8):jobs[f"e{i}"]=Task("mx_dxprojection.py",("eval",i),("clock",))
    jobs["summary"]=Task("mx_dxprojection.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="test":
        z=int(sys.argv[2])
        result(dict(cases=[v for i in range(z,z+4)for v in verify_solver(i)]))
    elif k=="clock":timed(out)
    elif k=="eval":execute(int(sys.argv[2]),out)
    else:finish(out)
