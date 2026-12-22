"""E20 paired synthetic parents. Independent labels via SciPy transition and input superposition."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import expm
import plantdata as pd, faults, synthetic
import sys
ROOT=RUN/"er/uncertain20"
ROOT.mkdir(exist_ok=True,parents=True)
GROUPS={"error":(367001,4096),"threshold":(367002,4096),"eval":(367003,8192),"shift":(367004,8192)}
DUR=np.arange(1,13)
ACTIONS=np.arange(-8,9)*.0025
SMALL=[0,8,16]

def setup(u):
    plan=np.repeat(u[:,0:1],len(ACTIONS),axis=1)
    plan[:,:,4:6]+=ACTIONS[None,:,None]
    return plan

def generation_sig():return np.array([sha(Path(__file__)),*faults.code()])

def make(job):
    tag,j=job
    dst=ROOT/f"{tag}_{j:03d}.npz"
    sig=generation_sig()
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],sig),"data signature")
        return
    root,n=GROUPS[tag]
    pd.SPLITS["load"]=(root,n)
    rng=np.random.default_rng([root,j,722])
    p,d,hist,nominal,zero=pd.inputs("load",j)
    plan=setup(nominal);N=len(p)
    force=rng.choice([-1,1],N)*rng.uniform(.08,.32 if tag=="shift" else .26,N)
    force[rng.random(N)<.10]=0.
    measured,_,state=pd.reference(p,d,hist,nominal,zero)
    Q=np.array([.0005,.01])
    obs=np.rint(measured/Q)*Q
    base,J=faults.history(p,hist)
    actual=p.copy();actual[:,[7,3]]*=1+d
    def build(v):
        m=np.zeros((7,7))
        m[:6,:6]=synthetic.matrix(*v)
        m[3,6]=1/v[1]
        return expm(m*pd.STEP)[:5]
    P=np.stack([build(q) for q in actual])
    # Simulate base reference, unit control perturbation and unit external step simultaneously.
    z=np.stack([state,np.zeros_like(state),np.zeros_like(state)],1)
    trace=[]
    for k in range(80):
        commands=np.stack([nominal[:,0,k//4],np.full(N,float(16<=k<24)),np.zeros(N)],1)
        z=np.einsum("nij,nkj->nki",P[:,:,:5],z)+P[:,None,:,5]*commands[:,:,None]
        z[:,2]+=P[:,:,6]
        tau=actual[:,2,None]*(z[...,0]-z[...,2])+actual[:,3,None]*(z[...,1]-z[...,3])
        trace.append(np.stack([z[...,0],z[...,4],z[...,2],tau],-1))
    allz=np.stack(trace,2)
    step=np.concatenate([np.zeros((N,1,4)),allz[:,2]],1)
    tick=np.arange(1,81)-12
    feed=None;truth=[]
    for r in DUR:
        pulse=step[:,tick.clip(min=0)]-step[:,(tick-4*r).clip(min=0)]
        response=allz[:,0]+pulse*force[:,None,None]
        new=response[:,3:16:4,:2]
        if feed is None:feed=new.copy()
        np.testing.assert_array_equal(new,feed)
        y=response[:,None]+allz[:,1:2]*ACTIONS[None,:,None,None]
        track=(np.square(y[...,2]-nominal[:,0:1].repeat(4,2)).mean(-1)**.5)*1000
        amps=np.abs(y[...,1]).max(2)
        peak=np.abs(y[...,3]).max(2)
        truth.append(np.stack([track+2*(amps+peak),amps,peak],2))
        if j==0:
            ext=zero[:4].copy();ext[:,3:3+r]=force[:4,None]
            for start in range(0,17,3):
                ids=np.minimum(np.arange(start,start+3),16)
                ref=pd.reference(p[:4],d[:4],hist[:4],plan[:4,ids],ext)[1]
                np.testing.assert_allclose(y[:4,ids][...,[2,1,3]],ref,atol=1.e-9,rtol=1.e-9)
    quant=Q*(2 if tag=="shift" else 1)
    save(dst,sig=sig,p=p,latent=d,hist=hist,plan=plan,base=base,J=J,clean=obs,force=force,
         feed=np.rint(feed/quant)*quant,truth=np.stack(truth,1))

def load(tag):
    rows={};code=generation_sig()
    for j in range(GROUPS[tag][1]//pd.BLOCK):
        with np.load(ROOT/f"{tag}_{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],code),"wrong shard")
            for k in a.files:
                if k!="sig":rows.setdefault(k,[]).append(a[k])
    return {k:np.concatenate(v) for k,v in rows.items()}

def main():
    verify();smoke="smoke" in sys.argv
    jobs=[(k,j) for k,(_,n) in GROUPS.items() for j in range(1 if smoke else n//pd.BLOCK)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
        for i,_ in enumerate(pool.map(make,jobs)):
            if (i+1)%16==0:print("shards",i+1,flush=True)
    if smoke:return
    stats={}
    hashes=set()
    for k,(seed,n) in GROUPS.items():
        a=load(k)
        check(a["truth"].shape==(n,12,17,3) and np.isfinite(a["truth"]).all(),"truth")
        hashes.update(tuple(z) for z in a["p"])
        stats[k]=dict(seed=seed,n=n,null=int((a["force"]==0).sum()),peak=float(np.abs(a["force"]).max()))
    check(len(hashes)==sum(n for _,n in GROUPS.values()),"duplicate plant")
    report("e20data",groups=stats,distinct=len(hashes),actions=ACTIONS.tolist(),duration_ms=(DUR*10).tolist())
if __name__=="__main__":main()
