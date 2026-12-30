"""Wall-clock software runs for a balanced subset. Verify both candidate recipes against sealed data."""
from of_live import *
from mx_ofsummary import SC_FILES
CLOCK_SIG=RTFILES+SC_FILES+("mx_ofsummary.py",DIR/"ofsummary/summary/done.json")
def systems():
    rng=np.random.default_rng(46511)
    table=[(r,int(i))for r in CPARENTS for j in range(4)for i in rng.choice(np.arange(j,72,4),3,replace=False)]
    return [[table[int(i)]for i in rng.permutation(len(table))]for _ in range(2)]
def clocked(out):
    m=load_control(["fuse"]);w=weigh()[0][0];models=live_models()
    loop();all_steps();terms_fn()
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(POOL_SIZE)as pool:
        pilot=sw_sample(4050011,0)
        run_live(pilot,m,w,models,4050011,0,worker,pool,False)
        for round0,actors in enumerate(systems()):
            for seed,i in actors:
                s=sw_sample(seed,i)
                v=run_live(s,m,w,models,seed,i,worker,pool,True)
                save(out/f"t{round0}_{seed}_{i}.npz",**v)
                print(round0,seed,i,v["flags"].round(2),v["mask"].sum(),flush=True)
                plant.robot.cache_clear()
    result(dict(rounds=2,subset=24,period_ms=50,gate_ms=275,pool=POOL_SIZE,seed=46511))
def close_clock(out):
    p=dep("clocked");rows=[];reports=[];err=[];data=[];steps=[];stages=[];observed={}
    for rep,actors in enumerate(systems()):
        for r,i in actors:
            v=dict(np.load(p/f"t{rep}_{r}_{i}.npz"))
            ready,chosen,active,h,elapsed,pick,wait=v["flags"];miss=int(v["mask"].sum())
            np.testing.assert_array_equal(v["steps"][:,0]>50,v["mask"])
            with np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz")as d:
                if not v["mask"][:25].any():
                    assert h==d["hyp"][0]
                    for name,src in (("gain","gain"),("feedback","feedback"),("edits","moves")):
                        gap=abs(v[name]-d[src][0,list(SLOTS)]).max()
                        assert gap<1.e-7;err.append(gap)
            with np.load(verify(DIR/"ofcontrol"/cid(r,i))/"eval.npz")as evaluation:
                t=evaluation["y"][0,0];base=t[0]
                if not miss:
                    gap=abs(v["y"]-t[SLOTS[int(chosen)]]).max()
                    assert gap<1.e-7;err.append(gap)
            ok=joint_contact(v["y"][:40],base[:40])["joint"]
            gain=base[1]-v["y"][1]
            row=dict(rep=rep,root=r,parent=i,ready=int(ready),picked=int(chosen),active=int(active),
                       misses=miss,clean=int(ready and not miss),joint=int(ok and active and not miss),
                       large=int(ok and active and not miss and gain>.01),slide_N=gain,plan_ms=elapsed,
                       late_ms=pick,wait_ms=wait,worst=v["steps"][:,0].max())
            rows.append(row);steps.append(v["steps"][:,0]);stages.append(v["stages"]);observed.setdefault((r,i),[]).append(row)
    for rep in (0,1,2):
        q=[a for a in rows if rep==2 or a["rep"]==rep]
        cost=np.array([a["plan_ms"]for a in q])
        reports.append(dict(rep=rep,runs=len(q),ticks=len(q)*64,
          **{k:sum(a[k]for a in q)for k in ("ready","active","misses","clean","joint","large")},
          plan_ms=np.median(cost),p95_ms=np.quantile(cost,.95),max_ms=cost.max()))
    export(out/"systems.csv",rows);export(out/"clock.csv",reports)
    stages=np.stack(stages)
    result(dict(rounds=2,systems=24,twice_active=sum(all(a["active"]for a in item)for item in observed.values()),
        twice_clean=sum(all(a["clean"]for a in item)for item in observed.values()),
        twice_joint=sum(all(a["joint"]for a in item)for item in observed.values()),
        agreements=sum(pair[0]["picked"]==pair[1]["picked"]for pair in observed.values()),
        checked=len(err),max_gap=float(max(err,default=0.)),step_p95=float(np.quantile(steps,.95)),
        stage_median_ms=np.median(stages,0).tolist(),stage_p95_ms=np.quantile(stages,.95,axis=0).tolist()))
def plan():
    verify_graph("ofsummary",True)
    return dict(clocked=Task("mx_ofclock.py",("time",),files=CLOCK_SIG,cpu=POOL_SIZE+2),
                summary=Task("mx_ofclock.py",("summary",),("clocked",)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="time":clocked(out)
    else:close_clock(out)
