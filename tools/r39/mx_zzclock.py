"""Timed, randomized order of execution. Timing is measured only for the primary history.
A zero action can be on time and is not credited as a successful intervention."""
from zz_clock import *
from mx_zxtrial import ROOTS,tag,TAGS
from mx_zytrial import RULES
from qx_stats import export
from mx_flow import Task,result,free_gpu,verify
import subprocess as sp,os
SEED=57001
def cases():
    rng=np.random.default_rng(SEED)
    keys=[(r,int(i))for r in ROOTS for k in range(4)for i in rng.choice(np.arange(k,72,4),6,replace=False)]
    return [(keys[h],rng.permutation(("ABC","rolling")).tolist())for h in rng.permutation(len(keys))]
def cpu(r,i,mode):
    key=tag(r,i);p=verify(DIR/"zxtrial"/key)
    with np.load(p/"legal.npz")as f:
        prep=int(f["tap"][0,TAGS.index("ABC")]);reference=f["move"][0,TAGS.index("ABC")]
    if mode=="ABC":
        y=np.load(verify(DIR/"zxtrial"/("act"+key))/"values.npz")["y"]
        score=y[:,:,TAGS.index("ABC")]
    else:
        from zy_live import B
        q=verify(DIR/"zytrial"/key)
        with np.load(q/"trial.npz")as f:
            y=f["y"];score=y[:,:,RULES.index("rolling")]
            reference=np.zeros((39,6))
            for j,u in enumerate(f["knots"][0,0,0]):reference+=B[:,j+2,None]*u
    stable=joint_contact(score,y[:,:,0])["joint"].all()
    return prep,reference,score[0,0],stable
def run(out):
    setup=initialize();m,w=setup[:2];data=[];cold=[];error=[];cmds=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(15)as pool:
        warm=sw_sample(4130011,0)
        for mode in ("ABC","rolling"):
            d,z,u,a=realtime(warm,4130011,0,setup,mode,worker,pool,False)
            cold.append(float(d["plan_ms"]))
        for (r,i),order in cases():
            s=sw_sample(r,i);base=episode(s,m,w,r,i)
            available=free_gpu()
            for index,mode in enumerate(order):
                tap,q,cpu_y,all_pass=cpu(r,i,mode)
                info,y,z,wire=realtime(s,r,i,setup,mode,worker,pool,True)
                assert tap==info["tap"]
                # First execution of each controller is timed. Reference checks start afterwards.
                if not info["misses"]:
                    replay=episode(s,m,w,r,i,info["tap"],wrap(z))
                    error.append(max(abs(replay["cmd"]-wire).max(),abs(replay["y"]-y).max()))
                issued=bool(info["active"]and not info["misses"])
                d=joint_contact(y,base["y"]);gain=base["y"][1]-y[1]
                same=bool(info["ready"]and not info["misses"])
                row=dict(root=r,parent=i,order=index,free_mb=available,**info,
                         raw_joint=int(d["joint"]),task=int(issued and d["task"]),joint=int(issued and d["joint"]),
                         large=int(issued and d["joint"]and gain>.01),over5=int(d["over5"]),
                         cpu_12=int(all_pass),joint_cpu12=int(all_pass and issued and d["joint"]),
                         change_rad=float(abs(z-q).max())if same else "",score_gap=float(abs(y-cpu_y).max())if same else "",
                         slide_N=gain)
                data.append(row);cmds.append(z)
            plant.robot.cache_clear()
            print(r,i,"tested",len(data),flush=True)
    assert max(error,default=0.)<1.e-7
    export(out/"systems.csv",data);np.savez(out/"realized.npz",moves=cmds)
    summary=[]
    for mode in ("ABC","rolling"):
        d=[v for v in data if v["mode"]==mode];col=lambda k:np.array([v[k]for v in d])
        diff=[v["change_rad"]for v in d if v["change_rad"]!=""]
        summary.append(dict(mode=mode,n=len(d),ticks=len(d)*64,
           **{k:int(col(k).sum())for k in ("ready","active","misses","raw_joint","task","joint","large","over5","cpu_12","joint_cpu12")},
           budget_ms=d[0]["budget_ms"],p50_ms=np.median(col("plan_ms")),p95_ms=np.quantile(col("plan_ms"),.95),
           max_ms=col("plan_ms").max(),slow_tick_ms=col("max_ms").max(),gate_ms=col("gate_ms").max(),cut_ms=col("cut_ms").max(),
           mean_N=col("slide_N").mean(),compared=len(diff),difference_rad=max(diff,default=0.),
           changed=int((np.array(diff)>1.e-6).sum())))
    export(out/"time.csv",summary)
    result(dict(seed=SEED,n=48,measured=len(data),replayed=len(error),max_gap=float(max(error,default=0.)),first_use_ms=cold,
                free_range_mb=[min(v["free_mb"]for v in data),max(v["free_mb"]for v in data)]))
def plan():
    refs=tuple(t for (r,i),_ in cases()for t in (DIR/"zxtrial"/tag(r,i)/"done.json",
           DIR/"zxtrial"/("act"+tag(r,i))/"done.json",DIR/"zytrial"/tag(r,i)/"done.json"))
    return {"stream":Task("mx_zzclock.py",files=TF+refs+("mx_zytrial.py","qx_stats.py"),gpu=9500)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
