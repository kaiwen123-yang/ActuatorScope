"""Speed ablation. Change only the command tangent subspace. Recheck the exact nonlinear loops."""
from mx_ofclock import *
import of_live as live
from contextlib import contextmanager
RS_CLOCK=CLOCK_SIG+("mx_ofclock.py",DIR/"ofclock/summary/done.json")
def basis16():
    # Smooth temporal projection onto 16 linear splines supported on 39 editable steps.
    k=np.linspace(0.,38.,16)
    a=np.maximum(0.,1.-abs(np.arange(39.)[:,None]-k)/(k[1]-k[0]))
    out=np.zeros((44,16));out[5:]=a
    return out,np.linalg.pinv(out[4:])
SPARSE,INVERSE=basis16()
def compact(pkt,kernel,rate,q0,qr,pool):
    cut,pref,_=pkt
    t0=perf_counter()
    ws=[v for g in HYPOTHESES for v in candidates(cut,kernel,rate,g)]
    basis0=SPARSE
    tangent=[pool.submit(linearise,dict(v,basis=np.ascontiguousarray(basis0[:,j:j+8])))for v in ws for j in range(0,16,8)]
    def slope(v):return slopes([dict(estimate=v)])[0]["feedback"]
    gain_deriv=[pool.submit(slope,v)for v in ws]
    geo=Geometry(q0)
    b=[]
    for j in range(9):
        z=[p.result()for p in tangent[2*j:2*j+2]]
        grad=np.concatenate([u["G"]for u in z],-1).reshape(30,16,6)
        lifted=np.einsum("nal,at->ntl",grad,INVERSE).reshape(30,240)
        b.append(dict(z[0],G=lifted,feedback=gain_deriv[j].result()))
    scale=motion_scales(dict(y=b[0]["output"]))[:6];proj=basis(geo,qr,scale)
    t1=perf_counter()
    blank=[pool.submit(replay_horizon,w,None,False,True)for w in ws]
    refs=[extend(q["output"],pref)for q in b]
    def replay_one(r,move,f):
        w=ws[r]
        p,m,c,*rest=w["inputs"]
        assert c[0]==BASE[0]and c[1]==BASE[1]
        ctrl=c.copy();ctrl[:2]+=f
        return replay_horizon(dict(w,inputs=(p,m,ctrl,*rest),fn=loop()),move,trace=True)
    def attempt(idx,ray,alpha):
        p,t,f=ray
        a=np.zeros((44,6));a[5:]=(p+t)*alpha;f=f*alpha
        table={};gain=np.inf
        if max(abs(p+t).max(),abs(ray[2]).max())<=1.e-10:return None
        for r in idx:
            v=replay_one(r,a,f)
            y=extend(v["y"],pref)
            if not qualifies(y,refs[r]):return None
            table[r]=v
            gain=min(gain,float(refs[r][1]-y[1]))
        return a,f,gain,table
    rows=[]
    for h in range(3):
        for mode,n in (("full",5),("local",3)):
            ctx=chosen_set(b,h,n)
            idx=(0,3,6,3*h+1,3*h+2)if n==5 else (3*h,3*h+1,3*h+2)
            rows.append((idx,pool.submit(direction,ctx,pref,proj,scale,mode,3.,1.,1.65)))
    trials=[]
    for idx,future in rows:
        ray=future.result()
        trials.append([pool.submit(attempt,idx,ray,ratio)for ratio in FD_RATIOS])
    t2=perf_counter()
    packets=[];waiting=[]
    for h in range(3):
        mv=np.zeros((3,44,6));fb=np.zeros((3,2));gain=np.zeros(3)
        idx=tuple(dict.fromkeys([3*h,3*h+1,3*h+2,0,3,6]))
        table={(r,0):blank[r].result()for r in idx}
        for k in (1,2):
            jobs=trials[2*h+k-1]
            best=max((p.result()for p in jobs if p.result()is not None),key=lambda q:q[2],default=None)
            if best:
                mv[k],fb[k],gain[k],cache=best
                for r in idx:
                    if r in cache:table[r,k]=cache[r]
                    else:waiting.append((table,r,k,pool.submit(replay_one,r,mv[k],fb[k])))
            else:
                for r in idx:table[r,k]=table[r,0]
            jobs.clear()
        packets.append((h,mv,fb,gain,table))
    for table,r,k,future in waiting:table[r,k]=future.result()
    data=[assembled(pkt,b,h,pkt[2],mv,fb,gain,table)for h,mv,fb,gain,table in packets]
    t3=perf_counter()
    return data,np.diff([t0,t1,t2,t3])*1000.,t3

@contextmanager
def engine(rank):
    old=live.plan_early
    assert rank in (16,40)
    if rank==16:live.plan_early=compact
    try:yield
    finally:live.plan_early=old
def run_pairs(out):
    m=load_control(["fuse"]);w=weigh()[0][0];models=live_models();loop();terms_fn();all_steps()
    rng=np.random.default_rng(46512)
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(POOL_SIZE)as pool:
        for rank in (16,40):
            with engine(rank):
                run_live(sw_sample(4050011,0),m,w,models,4050011,0,worker,pool,False)
        for seed,i in systems()[1]:
            s=sw_sample(seed,i)
            for rank in rng.permutation([16,40]):
                with engine(rank):
                    v=run_live(s,m,w,models,seed,i,worker,pool,True)
                save(out/f"r{rank}_{seed}_{i}.npz",**v)
                print(seed,i,rank,v["flags"].round(2),v["mask"].sum(),flush=True)
            plant.robot.cache_clear()
    result(dict(systems=24,rounds=1,ranks=[40,16],random=46512))
def verify_pairs(out):
    p=dep("clocked");rows=[];reports=[];gaps=[]
    m=load_control(["fuse"]);w=weigh()[0][0]
    for r,i in systems()[1]:
        s=sw_sample(r,i)
        with np.load(verify(DIR/"ofcontrol"/cid(r,i))/"eval.npz")as a:baseline=a["y"][0,:,0]
        for rank in (40,16):
            v=dict(np.load(p/f"r{rank}_{r}_{i}.npz"))
            ready,chosen,active,h,elapsed,pick,wait=v["flags"];miss=int(v["mask"].sum())
            np.testing.assert_array_equal(v["steps"][:,0]>50,v["mask"])
            j=int(chosen)
            if rank==40 and not v["mask"][:25].any():
                with np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz")as a:
                    np.testing.assert_allclose(v["edits"],a["moves"][0,list(SLOTS)],atol=1.e-9,rtol=0.)
            ok=big=unsafe=False
            if not miss:
                executed=[]
                for rep in (0,1):
                    for sub in (2,4):
                        z=execute(s,m,w,r,i,v["edits"][j],v["feedback"][j],rep,sub)
                        if not rep and sub==2:
                            gap=abs(z["scores"]-v["y"]).max()
                            assert gap<1.e-7;gaps.append(gap)
                        executed.append(z["scores"])
                a=np.stack(executed)
                flags=joint_contact(a[:,:40],baseline[:,:40])
                ok=flags["joint"].all();big=bool(ok and ((baseline-a)[:,1]>.01).all());unsafe=flags["over5"].any()
            rows.append(dict(root=r,parent=i,rank=rank,ready=int(ready),selected=j,active=int(active),misses=miss,
              joint4=int(ok),large4=int(big),over5=int(unsafe),planning=elapsed,late=pick,wait=wait,
              dynamics=v["stages"][0],search=v["stages"][1],remaining=v["stages"][2],worst=v["steps"][:,0].max()))
        plant.robot.cache_clear()
    for rank in (40,16):
        a=[q for q in rows if q["rank"]==rank]
        reports.append(dict(rank=rank,systems=len(a),**{k:sum(q[k]for q in a)for k in ("ready","active","misses","joint4","large4","over5")},
            **{k+"_p50":np.median([q[k]for q in a])for k in ("planning","dynamics","search","remaining")},
            p95=np.quantile([q["planning"]for q in a],.95)))
    export(out/"pairs.csv",rows);export(out/"speed.csv",reports)
    result(dict(systems=24,rounds=1,initialization=43201,conditions=4,ticks=3072,max_gap=float(max(gaps,default=0.)),checks=len(gaps)))
def plan():
    verify_graph("ofclock",True)
    return dict(clocked=Task("mx_ofspeed.py",("time",),files=RS_CLOCK,cpu=POOL_SIZE+2),
          summary=Task("mx_ofspeed.py",("summary",),("clocked",)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="time":run_pairs(out)
    else:verify_pairs(out)
