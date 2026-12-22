"""Six-axis calibration histories. Split by complete simulated robot, no hardware access."""
from common import *
import sixplant as a, engine26 as e
from concurrent.futures import ProcessPoolExecutor
import sys

ROOT=e.ROOT/"sense"
ROOT.mkdir(exist_ok=True,parents=True)
SPLITS={"fit":(368001,6144),"cal":(368002,1024),"dev":(368003,1024)}
D=np.r_[np.full(6,.18),np.full(6,.30)]
BATCH=32
T=240
EPS=.02
STD=np.array([.0005,.02])
QUANT=np.array([.0005,.01])

def sig():return np.array([sha(Path(f)) for f in (__file__,e.__file__,a.__file__,a.rig.__file__)])

def parent(root,j):
    q,F,x=a.sample(root,j)
    rng=np.random.default_rng([root,j,266])
    mass=a.LOADS[j%2]
    ts=np.arange(T)[:,None]*.001
    offset=np.sin(ts*rng.uniform(12,40,6))*rng.uniform(.009,.028,6)
    offset+=.009*np.sin(ts*rng.uniform(49,92,6))
    offset+=rng.uniform(-.015,.015,6)*(ts>=rng.uniform(.04,.17,6))
    other=q+.032*np.sin(ts*rng.uniform(15,38,6))+.011*np.sin(ts*rng.uniform(40,68,6))
    return mass,q,F/np.linalg.norm(F),x,q+offset,other

def observe(z):
    return np.stack([z[9::10,:6],z[9::10,24:30]],-1)
def probe(sim,cmd,center,full=True):
    y=observe(sim.run(center.reshape(2,6),cmd))
    cols=[]
    for j in range(12):
        change=np.eye(12)[j]*EPS
        high=observe(sim.run((center+change).reshape(2,6),cmd))
        low=observe(sim.run((center-change).reshape(2,6),cmd)) if full else y
        cols.append((high-low)/((2 if full else 1)*EPS))
    return y,np.stack(cols,-1)

def signals(raw,rng,mode):
    obs=np.rint(raw/QUANT)*QUANT
    if mode=="clean":return obs
    axis=rng.choice(6,2,replace=False)
    for i in axis:
        j=int(rng.integers(2,20));col=int(rng.integers(2))
        if mode=="stale":
            obs[j:j+4,i,col]=obs[j-1,i,col]
        else:
            count=3 if mode=="burst" else 1
            obs[j:j+count,i,col]+=rng.choice([-1.,1.])*STD[col]*rng.uniform(12.,45.)
    return obs

def one(root,j):
    mass,q,f,delta,cmd,probe_cmd=parent(root,j)
    sim=e.Simulator(mass,q)
    raw=observe(sim.run(delta,cmd,sub=4))
    pred,J=probe(sim,cmd,np.zeros(12))
    hist=cmd[8::10]-q
    # split ground truth from causal features and nominal metadata
    return dict(q=q,mass=mass,history=hist,raw=raw,nominal=pred,jac=J,truth=delta.flatten(),
             gravity=sim.nominal.gravity,M=sim.nominal.mass0,
             **{k:signals(raw,np.random.default_rng([root,j,90]),k) for k in ("clean","single","stale","burst")})

def block(job):
    key,b=job
    dest=ROOT/f"{key}_{b:04d}.npz"
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],sig()),"old shard")
        return
    r=[one(SPLITS[key][0],i) for i in range(b*BATCH,(b+1)*BATCH)]
    values={k:np.stack([v[k] for v in r]) for k in r[0]}
    check(all(np.isfinite(v).all() for v in values.values()),"finite")
    save(dest,sig=sig(),**values)

def data(key):
    rows={};version=sig()
    for b in range(SPLITS[key][1]//BATCH):
        with np.load(ROOT/f"{key}_{b:04d}.npz") as f:
            check(np.array_equal(f["sig"],version),"source")
            for k in f.files:
                if k!="sig":rows.setdefault(k,[]).append(f[k])
    return {k:np.concatenate(v) for k,v in rows.items()}

def main():
    verify();e.compile_engine()
    tasks=[(k,i) for k,(_,n) in SPLITS.items() for i in range(n//BATCH)]
    if "smoke" in sys.argv:tasks=[(k,0) for k in SPLITS]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        for j,_ in enumerate(pool.map(block,tasks)):
            if (j+1)%8==0:print("blocks",j+1,flush=True)
    if "smoke" in sys.argv:return
    rows={};qseen=set()
    for key in SPLITS:
        a0=data(key);n=len(a0["q"])
        qseen.update(tuple(x) for x in a0["q"])
        H=a0["jac"].reshape(n,-1,12)/np.tile(STD,24*6)[None,:,None]
        singular=np.linalg.svd(H,compute_uv=False)
        energy=(H.reshape(n,24,6,2,2,6)**2).sum((1,3,4))
        fraction=1-np.trace(energy,axis1=1,axis2=2)/energy.sum((1,2))
        rows[key]=dict(n=n,root=SPLITS[key][0],with_payload=int((a0["mass"]>0).sum()),
           median_neighbour_fraction=np.median(fraction),min_singular=stats(singular[:,-1]),
           condition=stats(singular[:,0]/singular[:,-1]))
    check(len(qseen)==sum(v[1] for v in SPLITS.values()),"shared q")
    report("e26a",splits=rows,sources=a.rig.SOURCES,teacher_substeps=4,predictor_substeps=2,engine=e.verify_engine())
if __name__=="__main__":main()
