"""Warm online choice of a physically available delay; latency and family-sampled cost only."""
from zg_live import *
from mx_zghold import EXAMPLES
from mx_zgwait import ROOT,tag,DIR,Task,verify,result,export
from pathlib import Path
import os,sys,json
SEED=57551
def panels():
    rng=np.random.default_rng(SEED)
    sample=[]
    for r in ROOT:
        for k in range(4):
            ids=[i for i in range(k,72,4)if(r,i)not in EXAMPLES]
            sample.extend((r,int(i),"panel")for i in rng.choice(ids,3,replace=False))
    sample+=[(r,i,"witness")for r,i in EXAMPLES]
    return [(sample[j],rng.permutation(("fixed","scheduled")).tolist())for j in rng.permutation(len(sample))]
def check(out):
    res=initialize();m,w=res[:2];rows=[];errors=[];warm=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(15)as pool:
        s=sw_sample(4130011,0)
        for rule in ("fixed","scheduled"):
            d,*_=timed(s,4130011,0,res,rule,worker,pool,False);warm.append(d["plan_ms"])
        for (r,i,block),order in panels():
            q=tag(r,i);prior=np.load(verify(DIR/"zgwait"/q)/"moves.npz")["u"][0]
            old=np.load(verify(DIR/"zgwait"/("a"+q))/"values.npz")["y"]
            s=sw_sample(r,i);base=episode(s,m,w,r,i)
            np.testing.assert_allclose(base["y"],old[0,0,0],atol=1.e-8,rtol=0.)
            for mode in order:
                d,v,u,cmd,plan=timed(s,r,i,res,mode,worker,pool)
                assert not d["tap"]
                L=d["lag"];status=joint_contact(v,base["y"])
                gain=base["y"][1]-v[1];legal=d["active"]and not d["misses"]
                if not d["misses"]:
                    replay=episode(s,m,w,r,i,0,wrap(u))
                    errors.append(max(abs(replay["cmd"]-cmd).max(),abs(replay["y"]-v).max()))
                match=joint_contact(old[:,:,1+L],old[:,:,0])
                rows.append(dict(root=r,i=i,group=block,**d,task=int(legal and status["task"]),
                       joint=int(legal and status["joint"]),large=int(legal and status["joint"]and gain>.01),
                       over5=int(status["over5"]),gain_N=gain,cpu_gap_rad=float(abs(plan-prior[L]).max()),
                       cpu12=int(match["joint"].all()),cpu_large=int((match["joint"]&((old[:,:,0,1]-old[:,:,1+L,1])>.01)).all())))
            plant.robot.cache_clear()
            print(r,i,len(rows),flush=True)
    assert max(errors,default=0.)<1.e-7
    export(out/"latency.csv",rows)
    totals=[]
    for mode in ("fixed","scheduled"):
        s=[v for v in rows if v["mode"]==mode and v["group"]=="panel"]
        col=lambda k:np.array([v[k]for v in s])
        totals.append(dict(mode=mode,n=len(s),ticks=len(s)*64,
             **{k:int(col(k).sum())for k in ("ready","active","misses","task","joint","large","over5","cpu12","cpu_large")},
             **{"L"+str(i):int((col("lag")==i).sum())for i in range(1,6)},
             p50=np.median(col("plan_ms")),p95=np.quantile(col("plan_ms"),.95),
             max_tick=col("max_tick").max(),cpu_max_rad=col("cpu_gap_rad").max(),
             changed=int((col("cpu_gap_rad")>1.e-6).sum()),mean_N=col("gain_N").mean()))
    export(out/"arm.csv",totals)
    result(dict(n=24,witness=2,cases=len(rows),warm=warm,gap=float(max(errors,default=0.)),replays=len(errors)))
def plan():
    f=TIME_FILES+("mx_zghold.py",DIR/"zgwait/summary/done.json")
    refs=tuple(DIR/"zgwait"/(s+tag(r,i))/"done.json"for (r,i,k),order in panels()for s in ("","a"))
    return {"time":Task("mx_zgclock.py",files=f+refs,gpu=8600)}
if __name__=="__main__":check(Path(os.environ["MX_OUT"]))
