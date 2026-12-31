"""Real D57 time, support-preserving fallback. Offline files are opened by the scorer after each episode."""
from wo_runtime import S,MODES,initialize,run,PEOPLE,tag,inputs,now,ThreadPoolExecutor,DIR,result,Task,verify,Path,os,np,export,joint_contact,sw_sample,NAMES
from mx_flow import free_gpu
SEED=65211
def grid():
    rng=np.random.default_rng(SEED)
    pos=[72*r+int(i)for r in range(2)for j in range(4)for i in rng.choice(np.arange(j,72,4),9,False)]
    assert len(set(pos))==72
    return [(int(n),tuple(rng.permutation(MODES)))for n in rng.permutation(pos)]
def score(z,H,method,d,note):
    j=0 if method!="center_projected"else 1
    valid=note["misses"]==0
    main=note["ready"]and valid
    updated=method=="previous"or not note["used"]or note["correction"]
    eligible=bool(main and updated)
    gap=float(abs(z-d["z"][0,j]).max())if main else ""
    h=float(abs(H-d["H"][0,j,1]).max())if eligible and method!="previous"and note["used"]else ""
    return dict(as_planned=int(eligible),action_delta=gap,observer_delta=h)
def execute(out):
    a=now();banks=initialize(True);cost=now()-a
    notes=[];warm=[];repeats=[];tapes=[];masks=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(18)as pool:
        for r,i in ((4280031,20),(4280032,28)):
            for mode in MODES:
                s=sw_sample(r,i)
                _,n,_,_=run(s,r,i,banks,mode,worker,pool,False)
                warm.append(dict(root=r,parent=i,method=mode,**n))
        for pos,(n,order)in enumerate(grid()):
            r,i=PEOPLE[n];s=sw_sample(r,i)
            for rank,mode in enumerate(order):
                free=free_gpu()
                record,detail,y,wire=run(s,r,i,banks,mode,worker,pool)
                repeat,X=run(s,r,i,banks,mode,worker,pool,False,record)
                e=float(max(abs(y-repeat).max(),abs(wire-X).max()))
                repeats.append(e);tapes.append(wire);masks.append(record["miss"])
                assert e<1.e-8
                # No file with a target or offline plan is passed into run().
                p=verify(DIR/"wocorrect"/tag(r,i))
                original=np.load(p/"test.npz")["y"];base=original[0,0,0]
                j=NAMES.index(mode);d=inputs(n)
                agreement=score(*record["action"],mode,d,detail)
                ok=joint_contact(y,base)
                offline=joint_contact(original,original[:,:,:1])
                full=bool(offline["joint"][:,:,j].all())
                realized=bool(detail["used"]and not detail["misses"])
                complete=bool(realized and ok["joint"])
                exact=bool(complete and agreement["as_planned"])
                notes.append(dict(root=r,parent=i,method=mode,rank=rank,available_mb=free,
                    **detail,**agreement,ref_cost_gap=float(abs(y-original[0,0,j]).max())if agreement["as_planned"]else "",
                    joint=int(complete),own_joint=int(exact),task=int(realized and ok["task"]),
                    large=int(complete and base[1]-y[1]>.01),high=int(ok["over5"]),gain_N=base[1]-y[1],
                    offline=int(full),also12=int(full and exact),replay=e))
            print(pos+1,len(notes),max(repeats),flush=True)
    rows=[]
    for mode in MODES:
        q=[z for z in notes if z["method"]==mode]
        assert len(q)==72
        d={k:sum(t[k]for t in q)for k in ("misses","proposed","valid","probe","ready","used","correction","as_planned",
              "joint","task","own_joint","large","high","offline","also12")}
        for k in ("plan_ms","correction_ms","peak_ms","capture_ms","integrate_ms","solve_ms","search_ms"):
            v=np.array([x[k]for x in q]);l,h=np.quantile(v,[.5,.95])
            d.update({k+"_p50":l,k+"_p95":h,k+"_max":v.max()})
        rows.append(dict(method=mode,n=len(q),ticks=len(q)*64,**d))
    export(out/"clock.csv",rows);export(out/"details.csv",notes);export(out/"warm.csv",warm)
    np.savez(out/"applied.npz",wire=tapes,slips=masks)
    result(dict(n=72,seed=SEED,runs=len(notes),ticks=64*len(notes),misses=sum(r["misses"]for r in notes),
        replay=max(repeats),load_s=cost))
def plan():
    pins=tuple(DIR/"wocorrect"/tag(*PEOPLE[n])/"done.json"for n,order in grid())
    prefix=tuple(DIR/"wocenter"/("t"+str(n//3*3))/"done.json"for n,order in grid())
    source=S+("mx_woclock.py","wo_runtime.py",DIR.parents[1]/"work/experiments/r39/wo_clock_plan.md",
         DIR/"wocorrect/summary/done.json")+pins+prefix
    return {"time":Task("mx_woclock.py",files=source,cpu=21,gpu=6500)}
if __name__=="__main__":execute(Path(os.environ["MX_OUT"]))
