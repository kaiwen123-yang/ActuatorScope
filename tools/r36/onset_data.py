"""E20C. Independent shifted-onset prefixes, always common across all future release choices."""
from common import *
import uncertain_data as ud, plantdata as pd, faults, synthetic
from scipy.linalg import expm
from concurrent.futures import ProcessPoolExecutor

ROOT=ud.ROOT/"onset"
ROOT.mkdir(exist_ok=True)
SETS={"clean":367005,"coarse":367006,"timing":367007}
N=4096

def sig():return np.array([sha(Path(__file__)),*ud.generation_sig()])

def shard(job):
    tag,j=job
    dst=ROOT/f"{tag}_{j:03d}.npz"
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],sig()),"age");return
    rng=np.random.default_rng([367022,SETS[tag],j])
    pd.SPLITS["load"]=(SETS[tag],N)
    p,d,hist,original,off=pd.inputs("load",j)
    plan=ud.setup(original);n=len(p)
    start=rng.integers(0,4,n) if tag=="timing" else np.full(n,3)
    amp=rng.uniform(.08,.26 if tag=="clean" else .32,n)*rng.choice([-1,1],n)
    amp[rng.random(n)<.10]=0.
    past,base_trace,cut=pd.reference(p,d,hist,original,off)
    quantum=np.array([.0005,.01])
    clean=np.rint(past/quantum)*quantum
    base,J=faults.history(p,hist)
    actual=p.copy();actual[:,[7,3]]*=1+d
    def make(x):
        A=np.zeros((7,7));A[:6,:6]=synthetic.matrix(*x);A[3,6]=1/x[1]
        return expm(pd.STEP*A)[:5]
    P=np.stack([make(x) for x in actual])
    z=np.stack([cut,np.zeros_like(cut),np.zeros_like(cut)],1)
    trace=[]
    for k in range(80):
        inputs=np.stack([original[:,0,k//4],np.full(n,float(16<=k<24)),np.zeros(n)],1)
        z=np.einsum("nij,nkj->nki",P[:,:,:5],z)+P[:,None,:,5]*inputs[:,:,None]
        z[:,2]+=P[:,:,6]
        tau=actual[:,None,2]*(z[...,0]-z[...,2])+actual[:,None,3]*(z[...,1]-z[...,3])
        trace.append(np.stack([z[...,0],z[...,4],z[...,2],tau],2))
    allz=np.stack(trace,2)
    step=np.concatenate([np.zeros((n,1,4)),allz[:,2]],1)
    t=np.arange(1,81)
    pos=step[np.arange(n)[:,None],np.maximum(0,t[None]-4*start[:,None])]
    feedback=None;truth=[]
    for u in range(12):
        stop=4+u
        x=allz[:,0]+amp[:,None,None]*(pos-step[:,np.maximum(0,t-4*stop)])
        if feedback is None:feedback=x[:,3:16:4,:2].copy()
        np.testing.assert_array_equal(feedback,x[:,3:16:4,:2])
        y=x[:,None]+allz[:,1:2]*ud.ACTIONS[None,:,None,None]
        q=y[...,2]-original[:,:1].repeat(4,axis=-1)
        peak=np.abs(y[...,[1,3]]).max(2)
        price=np.sqrt(np.square(q).mean(2))*1000+2*peak.sum(2)
        truth.append(np.concatenate([price[...,None],peak],2))
        if j==0:
            ext=(np.arange(20)[None]>=start[:6,None])*(np.arange(20)[None]<stop)*amp[:6,None]
            actions=[2,8,15]
            ref=pd.reference(p[:6],d[:6],hist[:6],plan[:6,actions],ext)[1]
            np.testing.assert_allclose(y[:6,actions][...,[2,1,3]],ref,atol=1.e-9,rtol=1.e-9)
    q=quantum*(1 if tag=="clean" else 2)
    save(dst,p=p,hist=hist,base=base,J=J,clean=clean,feed=np.rint(feedback/q)*q,plan=plan,force=amp,
         onset=start,latent=d,truth=np.stack(truth,1),sig=sig())

def load(tag):
    data={};code=sig()
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{tag}_{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],code),"version")
            for k in a.files:
                if k!="sig":data.setdefault(k,[]).append(a[k])
    return {k:np.concatenate(v) for k,v in data.items()}
if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as pool:
        for j,_ in enumerate(pool.map(shard,[(tag,i) for i in range(N//pd.BLOCK) for tag in SETS])):
            if (j+1)%16==0:print("shards",j+1,flush=True)
