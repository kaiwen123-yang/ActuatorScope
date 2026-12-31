"""Blindly preselect 24 of the new systems. Timed runs and independence checks."""
from zm_live import (models_live,ThreadPoolExecutor,run,Geometry,observe,plan as realtime_plan,controller,init_world,
                     sw_sample,plant,joint_contact,LIVE)
from zk_solve import wrap,episode
from mx_zmtrial import ROOTS,tag
from mx_flow import DIR,verify,Task,dep,result
from qx_stats import export
from pathlib import Path
import numpy as np,os,sys
CLOCK_SEED=49621
TASKS=("guard","wide")
LAG=5
def systems():
    rng=np.random.default_rng(CLOCK_SEED)
    cases=[(r,int(i))for r in ROOTS for j in range(4)for i in rng.choice(np.arange(j,72,4),3,replace=False)]
    return [(cases[i],rng.permutation(2))for i in rng.permutation(len(cases))]
def identity(m,w,n,reader,worker,pool):
    gaps=[]
    for i in (9,19):
        r=ROOTS[0];s=sw_sample(r,i);a=controller(s,m,w);env=init_world(s,r,i,2)
        y=[];cmd=[]
        try:
            for k in range(25):
                obs=env.sensed(k);y.append(obs)
                if not k:a.start_step(obs,s[0]["d"]["m0"],s[3])
                z=a.step(k,obs)[0];cmd.append(z)
                if k<24:env.advance(k,z)
            packet=observe(a,y,cmd,n)
        finally:env.reset_parameters()
        with np.load(verify(DIR/"zmtrial"/tag(r,i))/"legal.npz")as f:
            for h,mode in enumerate(TASKS):
                u,_,_=realtime_plan(packet,reader,0,pool,mode)
                gaps.append(abs(f["z"][0,2+h]-u).max())
    assert max(gaps)<1.e-9,gaps
    return float(max(gaps))
def timed(out):
    m,ws,n,reader=models_live();w=ws[0][0];data=[];replay=[];tapes=[];checked=0
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(15)as pool:
        gap=identity(m,w,n,reader,worker,pool)
        for (r,i),order in systems():
            s=sw_sample(r,i)
            base=episode(s,m,w,r,i)
            for t in order:
                mode=TASKS[t]
                mark,y,v,u=run(s,m,w,n,reader,r,i,LAG,mode,worker,pool,True)
                if not mark["misses"]:
                    np.testing.assert_array_equal(base["cmd"][:25+LAG],u[:25+LAG])
                    actual=v if mark["active"]else np.zeros_like(v)
                    ref=episode(s,m,w,r,i,z=wrap(actual))
                    replay.append(max(abs(y-ref["y"]).max(),abs(u-ref["cmd"]).max()));checked+=1
                duty=bool(mark["active"]and not mark["misses"])
                b=base["y"];ok=joint_contact(y,b)
                data.append(dict(root=r,parent=i,mode=mode,**mark,task=int(duty and ok["task"]),
                     joint=int(duty and ok["joint"]),large=int(duty and ok["joint"] and b[1]-y[1]>.01),
                     over5=int(ok["over5"]),slide=b[1]-y[1]))
                tapes.append(v)
            plant.robot.cache_clear()
    assert max(replay,default=0.)<1.e-7
    export(out/"systems.csv",data);np.savez(out/"tapes.npz",z=tapes)
    rows=[]
    for mode in TASKS:
        z=[v for v in data if v["mode"]==mode]
        col=lambda name:np.array([x[name]for x in z])
        rows.append(dict(mode=mode,n=len(z),ticks=len(z)*64,**{k:int(col(k).sum())for k in
          ("ready","active","misses","task","joint","large","over5")},mean_N=col("slide").mean(),
          p50=np.median(col("plan_ms")),p95=np.quantile(col("plan_ms"),.95),max_ms=col("max_ms").max(),
          cut_max_ms=col("cut_ms").max()))
    export(out/"time.csv",rows);result(dict(seed=CLOCK_SEED,models=[43201],lag=LAG,
          budget_ms=LAG*50+25,matched=checked,max_gap=float(max(replay,default=0.)),parity=gap))
def plan_graph():
    return {"stream":Task("mx_zmclock.py",files=LIVE+("mx_zmtrial.py","qx_stats.py",
         DIR/"zmtrial/summary/done.json",*tuple(DIR/"zmtrial"/tag(ROOTS[0],i)/"done.json"for i in (9,19))))}
def plan():return plan_graph()
if __name__=="__main__":timed(Path(os.environ["MX_OUT"]))
