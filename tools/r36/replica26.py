"""E26F. Frozen held-value challenge with matched 1/3 linearization budgets. Direct responses only."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys
from itertools import product
import jointnet as n, engine26 as e, sense26 as s, validate26 as v, tether26 as w, control26 as p
import score26 as r

ROOT=e.ROOT/"replica_v2"
ROOT.mkdir(exist_ok=True)
SEED=368006
N=96
TAG="stale"
FIXED=("nominal","ls","irls","gn3")
NEURAL=("plain","B","random","plain3","B3")
def sig():return np.array([sha(Path(__file__)),sha(Path(r.__file__)),*p.sig()])

def prepare():
    path=ROOT/"est.npz"
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],sig()),"estimate")
        return
    p.ROOTS[TAG]=SEED
    e.compile_engine()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",3))) as pool:rows=list(pool.map(p.pre,[(TAG,i) for i in range(N)]))
    raw={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    check("truth" not in raw,"no truth")
    predictions=v.estimate(raw,(TAG,),("plain","B","random"))[TAG]
    save(path,sig=sig(),obs=raw[TAG],**predictions)

def task(i):
    path=ROOT/f"{i:04d}.npz"
    identity=np.array([*VERSION,sha(ROOT/"est.npz")])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],identity),"cached trial")
        return
    mass,q,axis,teacher,hist,_=s.parent(SEED,i)
    sim=e.Simulator(mass,q)
    with np.load(ROOT/"est.npz") as a:
        check(np.array_equal(a["sig"],VERSION),"parameters")
        est={k:a[k][i] for k in a.files if k not in ("obs","sig")}
        est["gn3"]=v.nonlinear(sim,hist,a["obs"][i],est["ls"])
        for k,j in product(("plain","B"),SEEDS):
            est[f"{k}3_{j}"]=v.nonlinear(sim,hist,a["obs"][i],est[f"{k}_{j}"])
    cmds,geom,poses,levels=p.candidates(sim,axis,SEED,i)
    indices=(w.TEAM[:,None]*9+np.arange(9)).flatten()
    # Complete six-way menu, not the three other directions in the restricted line benchmark.
    def simulate(d,substeps):
        cache={};val=[]
        for index in indices:
            cmd=cmds[index]
            key=cmd.tobytes()
            if key not in cache:cache[key]=w.run(sim,d.reshape(2,6),cmd,axis,substeps)
            val.append(cache[key])
        a=np.stack(val)
        check(a.shape==(54,17) and np.isfinite(a).all(),"rollouts")
        return a
    allpred={k:simulate(x,2) for k,x in est.items()}
    actual=simulate(teacher,4)
    save(path,sig=identity,actual=actual,levels=levels,**allpred,**{"theta_"+k:v for k,v in est.items()})

def score():
    records=[]
    for i in range(N):
        with np.load(ROOT/f"{i:04d}.npz") as a:
            check(np.array_equal(a["sig"],np.array([*VERSION,sha(ROOT/"est.npz")])),"sig")
            records.append({k:a[k] for k in a.files})
    targets=np.stack([a["actual"] for a in records])
    feasible=w.feasible(targets)
    peak=np.where(feasible,targets[:,:,0],0.).max(1)
    ref=np.stack([s.parent(SEED,i)[3].flatten() for i in range(N)])
    table={};groups={}
    for margin in r.MARGINS:
        values={}
        for method in (*FIXED,*NEURAL,"oracle"):
            rows=[];params=[]
            for seed in SEEDS:
                key=method if method in FIXED else "actual" if method=="oracle" else f"{method}_{seed}"
                x=np.stack([a[key] for a in records])
                valid=w.feasible(x,0 if method=="oracle" else margin)
                best=np.where(valid,x[:,:,0],-1.).argmax(1)
                usable=valid.any(1);ix=np.arange(N)
                y=targets[ix,best]*usable[:,None]
                passed=feasible[ix,best]&usable
                effective=y[:,0]*passed
                rows.append(np.column_stack([effective,passed,~usable,y[:,0],x[ix,best,0]*usable,
                          (best%9==8)&passed,peak-effective,np.where(usable,best,-1),y]))
                if method!="oracle":
                    params.append(abs(np.stack([a["theta_"+key] for a in records])-ref))
            values[method]=np.stack(rows)
            if params:table[method]=np.stack(params).reshape(-1,2,6).mean((0,2)).tolist()
        pairs={}
        for new,base in (("B","plain"),("B","gn3"),("B","irls"),("B","ls"),("B","random"),("B","nominal"),
                         ("B3","plain3"),("B3","gn3"),("B3","B"),("plain3","plain")):
            pairs[new+"_over_"+base]=r.compare(values[new],values[base])
        groups[str(margin)]=dict(table={k:r.summarize(z) for k,z in values.items()},pairs=pairs)
        save(ROOT/f"values_{margin}.npz",sig=VERSION,**values)
    report("e26f",seed=SEED,n=N,input=TAG,groups=groups,mae=table,columns=w.COLUMNS)
if __name__=="__main__":
    verify();VERSION=sig()
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    else:
        e.compile_engine()
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
            for i,_ in enumerate(pool.map(task,range(N))):
                if (i+1)%4==0:print("fresh",i+1,N,flush=True)
        score()
