"""D15. Same 128 P19 hypotheses, state innovation vs likelihood update on D5 parents."""
import support as s
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys

ROOT=RUN/"dr/d15"
ROOT.mkdir(parents=True,exist_ok=True)
MODES=("base","cut_i","cut_pair","state","weight","both")

def update(z,q,i,alpha,angle):
    new=z.copy()
    if angle:
        shift=alpha*(q-z[:,0])
        new[:,0]+=shift
        new[:,2]+=shift
        np.testing.assert_allclose(new[:,0]-new[:,2],z[:,0]-z[:,2],rtol=1e-10,atol=1e-12)
    new[:,4]+=alpha*(i-z[:,4])
    return new

def compare(v,ll,y):
    w=np.exp(ll-ll.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    pred=np.einsum("nw,nwad->nad",w,v)
    cost=lambda a:a[...,0]+2*a[...,1]+2*a[...,2]
    target=cost(y);est=cost(pred)
    pick=est.argmin(1)
    ix=np.arange(len(pick))
    regret=target[ix,pick]-target.min(1)
    miss=y[ix,pick,2]-pred[ix,pick,2]
    failure=((y[:,:,2]-v[...,2].max(1))>.1).all(1)
    high=(miss>.1).astype(float)
    fork=np.abs((target[:,1:]-target[:,:1])-(est[:,1:]-est[:,:1])).mean(1)
    return np.column_stack([regret,miss,failure,pick,miss.clip(min=0),high,fork,1/(w*w).sum(1),
                         np.abs(y[:,:,1]-pred[:,:,1]).mean(1),np.abs(y[:,:,2]-pred[:,:,2]).mean(1)])

def step(tag,start):
    source=s.DIR/f"{tag}_{start:04d}.npz"
    f=ROOT/source.name
    identity=np.array([sha(Path(__file__)),sha(source),sha(Path(s.__file__)),sha(Path(s.ref.__file__).with_suffix(".cpp"))])
    if f.exists():
        check(np.array_equal(np.load(f)["signature"],identity),"shard")
        return
    with np.load(source) as a:
        check(a["code"].item()==sha(Path(s.__file__)),"bank")
        x,r,ll,v=[a[k] for k in ("x","r","ll","v")]
    n=len(x);N=n*s.W
    p,m=[np.tile(g,(n,1)) for g in s.hypotheses()]
    q=x[:,:,5].repeat(s.W,0);u=q+x[:,:,1].repeat(s.W,0);i=x[:,:,3].repeat(s.W,0)
    z=s.sim.initial(u);z[:,0]=z[:,2]=q[:,0];z[:,4]=i[:,0]
    def advance(z,h):
        return s.sim.rollout(s.ref.build(RUN/"tmp/phys",True),z,p,m,np.zeros_like(h),h[:,None],np.zeros((N,1)),8)[1][:,0]
    def forecast(state):
        y,_=s.outcomes(state,p,m,np.zeros((N,200)),r.repeat(s.W,0),8)
        return y.reshape(n,s.W,3,3)
    end=advance(z,u[:,1:].repeat(20,1))
    if start==0:np.testing.assert_allclose(forecast(end),v,rtol=2e-10,atol=2e-10)
    ci=forecast(update(end,q[:,-1],i[:,-1],1.,False))
    cp=forecast(update(end,q[:,-1],i[:,-1],1.,True))
    likelihood=np.zeros(N)
    for k in range(1,12):
        prior=advance(z,u[:,k:k+1].repeat(20,1))
        likelihood-=.65*np.log1p(((prior[:,0]-q[:,k])/.004)**2+((prior[:,4]-i[:,k])/.08)**2)
        z=update(prior,q[:,k],i[:,k],.5,True)
    corrected=forecast(z)
    ll2=likelihood.reshape(n,s.W)
    check(all(np.isfinite(a).all() for a in (corrected,ll2,ci,cp)),"finite")
    # Scoring only. No label in the state or likelihood path.
    y=np.load(source)["y"]
    variants=((v,ll),(ci,ll),(cp,ll),(corrected,ll),(v,ll2),(corrected,ll2))
    save(f,signature=identity,**{k:compare(vv,wt,y) for k,(vv,wt) in zip(MODES,variants)})

def block(job):
    step(*job)

def score():
    out={}
    for tag in ("standard","offset"):
        pieces=[np.load(ROOT/f"{tag}_{j:04d}.npz") for j in range(0,s.SIZE,32)]
        a={k:np.concatenate([f[k] for f in pieces]) for k in MODES}
        ref=np.load(s.DIR/(tag+".npz"))["P19"]
        np.testing.assert_allclose(a["base"][:,:4],ref,atol=1e-8,rtol=1e-8)
        stats={}
        for k,x in a.items():
            check(x.shape==(2048,10) and np.isfinite(x).all(),"scores")
            d=(a["base"]-x)[:,[0,4,6,9]]
            gen=np.random.default_rng(363103)
            dist=np.concatenate([d[gen.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(100)])
            stats[k]=dict(means=x.mean(0).tolist(),wrong_under=int(x[:,5].sum()),unavoidable=int(x[:,2].sum()),
                 tail103=float(np.sort(x[:,0])[-103:].mean()),switches=int((a["base"][:,3]!=x[:,3]).sum()),
                 gains=d.mean(0).tolist(),interval=np.quantile(dist,[.025,.975],axis=0).tolist())
        out[tag]=stats
    report("d15",parents_each=2048,worlds=128,results=out,columns=["regret","miss_Nm","forced","mean_index",
       "under_Nm","miss_gt_0.1_Nm","effect_mae","ess","I_mae_A","shaft_mae_Nm"],
       gain_columns=["regret","under_Nm","effect_mae","shaft_mae_Nm"])

if __name__=="__main__":
    verify()
    s.ref.build(RUN/"tmp/phys",True)
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as pool:
        jobs=[(tag,k) for k in range(0,s.SIZE,32) for tag in ("standard","offset")]
        for j,_ in enumerate(pool.map(block,jobs)):
            if (j+1)%16==0:print("D15 checked",j+1,flush=True)
    score()
