"""Same three networks, simultaneous response adjoints on the device. Separate latency and controller tests."""
import os,sys,json,numpy as np,torch,csv
from pathlib import Path
import zm_live as live
from zm_live import models_live,ThreadPoolExecutor,sw_sample,run,plant,joint_contact,LIVE
from zn_graph import Engine,FastLift,attach,snapshot
from mx_zmclock import systems
from zk_solve import wrap,episode,belief,prep
from mx_zldata import reconstruct
from zl_tangent import Lift,linearize
from mx_flow import DIR,Task,result,verify
from qx_stats import export
TEST=(("wide",5),("wide",3))
F=LIVE+("zn_graph.py","mx_zmclock.py","mx_zldata.py","qx_stats.py",DIR/"zmclock/stream/done.json")
def validate(m,w,n,reader):
    data=[]
    for i in (9,19,22,32):
        s=sw_sample(4090031,i);a,d=prep(s,m,w,4090031,i)
        W,p=reconstruct(a,d,n);b,G=linearize(W)
        A=Lift(p,b["trace"],reader)
        v=np.stack([b["trace"]]*12);u=np.random.default_rng(i).normal(size=(12,39,6))*.0001
        data.append((d,p,b,G,belief(d,n)[0],A.gradients(G)[0],A.forecast(v,u),v,u))
    eng=Engine(n,reader);diff=[]
    for d,p,b,G,mu,T,y,v,u in data:
        q=eng.measure(d)[0];B=FastLift(p,b,eng)
        t=B.gradients(G)
        diff.append([abs(q-mu).max(),np.linalg.norm(T-t)/max(1.e-10,np.linalg.norm(T)),abs(B.forecast(v,u)-y).max()])
    maxima=np.max(diff,0);print("engine check",maxima,flush=True)
    assert np.isfinite(maxima).all()and maxima[0]<1.e-4 and maxima[1]<.005 and maxima[2]<1.e-4
    return eng,maxima
def bench(out):
    m,ws,n,reader=models_live();w=ws[0][0];eng,diff=validate(m,w,n,reader)
    old=verify(DIR/"zmclock/stream")
    tab=list(csv.DictReader(open(old/"systems.csv")));base_tapes=np.load(old/"tapes.npz")["z"]
    live.observe=snapshot;live.learned=attach
    rows=[];tapes=[];ev=[];cmd_error=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(15)as pool:
        warm=sw_sample(4090031,9)
        # Warm both streams before measuring.
        run(warm,m,w,eng,eng,4090031,9,3,"wide",worker,pool,False)
        for (r,i),order in systems():
            s=sw_sample(r,i)
            base=episode(s,m,w,r,i)
            for k in order:
                mode,L=TEST[k]
                z,y,u,c=run(s,m,w,eng,eng,r,i,L,mode,worker,pool,True)
                if not z["misses"]:
                    np.testing.assert_array_equal(base["cmd"][:25+L],c[:25+L])
                    move=u if z["active"]else np.zeros_like(u)
                    replay=episode(s,m,w,r,i,z=wrap(move))
                    ev.append(max(abs(replay["y"]-y).max(),abs(c-replay["cmd"]).max()))
                    if L==5:
                        ix=next(j for j,t in enumerate(tab)if int(t["root"])==r and int(t["parent"])==i and t["mode"]==mode)
                        cmd_error.append(abs(u-base_tapes[ix]).max())
                good=bool(z["active"]and not z["misses"])
                flags=joint_contact(y,base["y"])
                gain=base["y"][1]-y[1]
                rows.append(dict(root=r,parent=i,lag=L,**z,task=int(good and flags["task"]),
                      joint=int(good and flags["joint"]),large=int(good and flags["joint"]and gain>.01),
                      over5=int(flags["over5"]),slide=gain))
                tapes.append(u)
            plant.robot.cache_clear()
    assert max(ev,default=0.)<1.e-7
    export(out/"systems.csv",rows);np.savez(out/"tapes.npz",z=tapes)
    totals=[]
    for mode,L in TEST:
        sub=[v for v in rows if v["lag"]==L]
        col=lambda k:np.array([s[k]for s in sub])
        totals.append(dict(lag=L,n=len(sub),ticks=len(sub)*64,budget_ms=50*L+25,
             **{k:int(col(k).sum())for k in ("ready","active","misses","task","joint","large","over5")},
             mean_N=col("slide").mean(),p50=np.median(col("plan_ms")),p95=np.quantile(col("plan_ms"),.95),
             max_ms=col("max_ms").max(),cut_max_ms=col("cut_ms").max()))
    export(out/"clock.csv",totals)
    result(dict(matched=len(ev),closed_gap=float(max(ev,default=0.)),device=diff.tolist(),
            compare=len(cmd_error),plan_max_change_rad=float(max(cmd_error,default=0.)),
            plan_over_1e_6=int((np.array(cmd_error)>1.e-6).sum())))
def plan():return {"stream":Task("mx_znclock.py",files=F,gpu=6500)}
if __name__=="__main__":bench(Path(os.environ["MX_OUT"]))
