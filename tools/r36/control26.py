"""Frozen E26C control benchmark. Common candidate stream, independent counterfactual labels."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys
import engine26 as e, jointnet as n, sense26 as s, validate26 as v, tether26 as w

ROOT=e.ROOT/"pull"
ROOT.mkdir(exist_ok=True)
ROOTS={"clean":368004,"burst":368005}
N=96
ARMS=("nominal","ls","irls","gn3","plain","B","random")
MENUS={"fixed":np.array([0]),"line":w.LINE,"team":w.TEAM}
def sig():return np.array([sha(Path(__file__)),sha(Path(w.__file__)),*v.artifact()])

def pre(job):
    mode,i=job
    seed=ROOTS[mode]
    mass,q,axis,d,cmd,_=s.parent(seed,i)
    sim=e.Simulator(mass,q)
    yy=s.observe(sim.run(d,cmd,4))
    obs=s.signals(yy,np.random.default_rng([seed,i,90]),mode)
    base,J=s.probe(sim,cmd,np.zeros(12))
    return dict(q=q,mass=mass,history=cmd[8::10]-q,nominal=base,jac=J,gravity=sim.nominal.gravity,M=sim.nominal.mass0,**{mode:obs})

def prepare(mode):
    dst=ROOT/f"est_{mode}.npz"
    identity=sig()
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],identity),"source")
        return
    e.compile_engine()
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(pre,[(mode,j) for j in range(N)]))
    a0={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    check("truth" not in a0 and "axis" not in a0,"teacher access")
    models=v.estimate(a0,(mode,),("plain","B","random"))[mode]
    save(dst,**models,obs=a0[mode],sig=identity)
    print("prepared",mode,N,flush=True)

def candidates(sim,axis,root,i):
    poses,levels=w.make_menu(sim,axis,root,i)
    cmds=[];rigid=[]
    for q in poses:
        for level in levels:
            cmd,ok=w.schedule(sim,q,axis,level)
            cmds.append(cmd);rigid.append(ok)
    return np.array(cmds),np.array(rigid).reshape(9,9),poses,levels

def forward(sim,d,cmds,axis,sub):
    cache={}
    rows=[]
    for u in cmds:
        key=u.tobytes()
        if key not in cache:cache[key]=w.run(sim,d,u,axis,sub)
        rows.append(cache[key])
    values=np.stack(rows).reshape(9,9,-1)
    check(values.shape==(9,9,len(w.COLUMNS)) and np.isfinite(values).all(),"rollout")
    return values

def trial(job):
    mode,i=job;root=ROOTS[mode]
    path=ROOT/f"{mode}_{i:04d}.npz"
    ident=np.array([*IDENT,sha(ROOT/f"est_{mode}.npz")])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],ident),"control shard")
        return i
    mass,q,axis,teacher,cmd,_=s.parent(root,i)
    sim=e.Simulator(mass,q)
    with np.load(ROOT/f"est_{mode}.npz") as pack:
        check(np.array_equal(pack["sig"],IDENT),"source lineage")
        estimates={k:pack[k][i] for k in pack.files if k not in ("sig","obs")}
        estimates["gn3"]=v.nonlinear(sim,cmd,pack["obs"][i],estimates["ls"])
    commands,geom,poses,levels=candidates(sim,axis,root,i)
    check(len(estimates)==13,"methods")
    rows={}
    for k,d in estimates.items():
        rows[k]=forward(sim,d.reshape(2,6),commands,axis,2)
    # Never use the simulated hidden plant in any predictive branches or the common reference.
    actual=forward(sim,teacher,commands,axis,4)
    save(path,sig=ident,levels=levels,poses=poses,geom=geom,actual=actual,mass=np.array(mass),
         **rows,**{"theta_"+k:y for k,y in estimates.items()})
    return i

def select(values,menu,guard=.02):
    # Local flattened index within the restricted menu. -1 is abstention.
    y=values[menu].reshape(-1,len(w.COLUMNS))
    ok=w.feasible(y,guard)
    if not ok.any():return -1
    idx=np.argmax(np.where(ok,y[:,0],-np.inf))
    return int(9*menu[idx//9]+idx%9)

def read(mode,i):
    return np.load(ROOT/f"{mode}_{i:04d}.npz")

if __name__=="__main__":
    verify()
    IDENT=sig()
    if sys.argv[1]=="prepare":prepare(sys.argv[2])
    else:
        e.compile_engine()
        tasks=[(m,i) for i in range(N) for m in ROOTS]
        if sys.argv[1]=="smoke":tasks=tasks[:2]
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
            for k,x in enumerate(pool.map(trial,tasks)):
                if (k+1)%4==0:print("completed",k+1,len(tasks),flush=True)
        print("queue complete",flush=True)
