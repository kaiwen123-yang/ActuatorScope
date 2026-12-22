"""ABC1. Simulated report channel, admissible inputs and paired scoring; no device I/O."""
from common import *
import abc_plant as plant
from scipy.special import ndtr, softmax
from concurrent.futures import ProcessPoolExecutor
import sys

CHANNELS={"clean":(.001,.04),"coarse":(.003,.13),"burst":(.001,.04),"stale":(.001,.04)}
QUANT=np.array([.001,.02])
def read(tag,j):
    with np.load(plant.blocks(tag)[j]) as f:
        check(str(f["source"])==plant.identity() and f["seed"]==plant.ROOTS[tag][0],"version")
        return {k:f[k].astype(float) for k in f if k not in ('source','seed')}
def price(y):
    return y[...,0]+2*(y[...,1]+y[...,2])

def observe(z,seed,j,kind,truth=None):
    # Same device draw and standardized noise for the different sensor views.
    rng=np.random.default_rng([seed,j,552])
    n=len(z["task"]);ids=np.arange(n)
    draw=rng.integers(32,size=n)
    true=draw if truth is None else truth
    h=z["refh"][ids,true];post=z["refpost"][ids,true]
    sigma=np.array(CHANNELS[kind])
    noise=rng.normal(size=h.shape)
    y=h+sigma*noise
    addon=rng.normal(size=(n,1,4,2))
    new=post+sigma*addon
    starts=rng.integers(5,22,n)
    col=rng.integers(0,2,n)
    bump=rng.choice([-1,1],n)*rng.uniform(6.,20.,n)
    if kind in ("burst","stale"):
        for i in range(3):
            ix=ids,starts+i,col
            if kind=="burst":y[ix]+=bump*sigma[col]
            else:y[ix]=y[ids,starts-1,col]
    return true,np.rint(y/QUANT)*QUANT,np.rint(new/QUANT)*QUANT,sigma

def loglike(pred,y,sigma):
    e=(pred-y[:,None])/sigma
    r=QUANT/(2*sigma)
    # Symmetry prevents catastrophic cancellation in the high tail.
    a=-np.abs(e)
    return np.log(np.maximum(ndtr(a+r)-ndtr(a-r),1.e-250))

def costs(w,c):
    return (w[...,None]*c).sum(1)
def picked(q,action):
    return q[np.arange(len(q)),action]
def rolling(w,c,post,pred,sigma,kind):
    pick=costs(w,c).argmin(1)
    a=pick//3;ix=np.arange(len(a))
    delta=loglike(pred[ix,:,a],post[ix,a],sigma).sum((-1,-2))
    new=softmax(np.log(w.clip(1.e-275))+delta,axis=1)
    plan=costs(new,c).reshape(-1,3,3)[ix,a].argmin(1)
    return 3*a+plan
def choose(plantcase,seed,j,kind):
    z=plantcase
    true,y,post,sig=observe(z,seed,j,kind)
    n=len(true);ids=np.arange(n)
    raw=price(z["refy"])
    c=raw.mean(-1);truth=c[ids,true]
    # In-library diagnostic Bayes. This is never a learned-model input.
    l=loglike(z["refh"],y,sig)
    short=l[:,:,-8:].sum((-1,-2))
    full=l.sum((-1,-2))
    def oracle(mask):
        return softmax(np.where(mask,short,-np.inf),axis=1)
    bits=plant.BITS
    agree=bits[None]==bits[true,None]
    uniform=np.full_like(short,1./32)
    weights={"prior":uniform,"V0":softmax(short,1),"V1":softmax(full,1),
             "V2_clock":oracle(agree[:,:,1]),"preload":oracle(agree[:,:,3]),
             "V4_partial":oracle(agree[:,:,[0,1,4]].all(-1)),
             "angle_only":softmax(l[...,0].sum(-1),1),
             "V3_state":oracle((z["refx"]==z["refx"][ids,true,None]).all(-1)),
             "V5":np.eye(32)[true]}
    w=weights["V1"];posterior=costs(w,c)
    actions={k:costs(v,c).argmin(1) for k,v in weights.items()}
    actions["MAP"]=c[ids,w.argmax(1)].argmin(1)
    actions["median_world"]=c[ids,(w@bits>=.5).astype(int)@(2**np.arange(5))].argmin(1)
    actions["replan"]=rolling(w,c,post,z["refpost"],sig,kind)
    actions["keep"]=np.full(n,4)
    lo=price(z["lowy"]).mean(-1)
    ll=loglike(z["lowh"],y,sig)
    low=softmax(ll.sum((-1,-2)),1)
    actions["coarse_full"]=costs(low,lo).argmin(1)
    actions["coarse_map"]=lo[ids,low.argmax(1)].argmin(1)
    actions["coarse_live"]=rolling(low,lo,post,z["lowpost"],sig,kind)
    actions["robust"]=costs(softmax((-2*np.log1p(((z["lowh"]-y[:,None])/sig)**2/3)).sum((-1,-2)),1),lo).argmin(1)
    # A single internally consistent system at the posterior mean of physical parameters.
    # Integrate a batch of these point systems using the same equations.
    for label,prob in [("mean",w),("coarse_mean",low)]:
        params=(prob[...,None]*z["p"]).sum(1);params[:,12]=np.rint(params[:,12])
        # One command per parent, not per particle: pad explicitly for the native batch ABI.
        # Use the helper that expands commands via contiguous groups of 32 copies.
        tmp=np.broadcast_to(params[:,None],z["p"].shape)
        out=plant.simulate(tmp,z["command"],4 if label=="mean" else 2)[-1][:,0]
        actions[label]=price(out).mean(-1).argmin(-1)
    ideal=truth.min(1)
    data={"task":z["task"],"mode":true,"V6":raw[ids,true].min(1).mean(1),
        "EVPI":posterior.min(1)-(w*c.min(2)).sum(1),
        "ptrue":w[ids,true],"ess":1/(w*w).sum(-1),
        "conflict":1-(w*(c.argmin(2)==actions["V1"][:,None])).sum(1),
        "exact_match":(np.rint(z["refh"]/QUANT)==np.rint(z["refh"][ids,true,None]/QUANT)).all((-1,-2)).sum(1),
        "map_risk":picked(posterior,actions["MAP"])-posterior.min(1),
        "mean_risk":picked(posterior,actions["mean"])-posterior.min(1),
        "gap":np.sort(posterior,axis=1)[:,1]-posterior.min(1)}
    for k,a in actions.items():
        data[k]=picked(truth,a)
        data["a_"+k]=a
    check(np.all(data["EVPI"]>=-1e-7) and np.all(ideal>=data["V6"]-1e-7),"upper bounds")
    return data

def row(job):
    tag,j=job;z=read(tag,j)
    return {name:choose(z,plant.ROOTS[tag][0],j,name) for name in CHANNELS}
def ci(x,seed=371023):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(seed)
    # Interleaved balanced four-family design. Within-family checks use simple paired resampling.
    vals=[]
    for _ in range(20):
        idx=rng.integers(len(x),size=(250,len(x)))
        vals.extend(x[idx].mean(1))
    return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
def score(tag):
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        r=list(pool.map(row,[(tag,j) for j in range(len(plant.blocks(tag)))]))
    groups={};pack={}
    for ch in CHANNELS:
        z={k:np.concatenate([d[ch][k] for d in r]) for k in r[0][ch]}
        pack.update({ch+"_"+k:v for k,v in z.items()})
        result={}
        for family in range(-1,4):
            m=z["task"]>=0 if family<0 else z["task"]==family
            q={k:v[m] for k,v in z.items()};N=int(m.sum())
            means={k:float(v.mean()) for k,v in q.items() if not k.startswith("a_")}
            diff={}
            for a,b in [("prior","V1"),("V0","V1"),("V0","V2_clock"),("V0","V3_state"),("V0","V4_partial"),
                        ("V1","V5"),("V5","V6"),("MAP","V1"),("mean","V1"),("median_world","V1"),
                        ("V1","replan"),("coarse_map","coarse_full"),("coarse_mean","coarse_full"),
                        ("coarse_full","coarse_live"),("coarse_full","robust")]:
                x=q[a]-q[b]
                diff[a+"-"+b]=dict(delta=ci(x) if family<0 else [float(x.mean())],
                   better=int((x>1e-7).sum()),worse=int((x< -1e-7).sum()),
                   changed=int((q["a_"+a]!=q["a_"+b]).sum()) if b!="V6" else None,
                   worst5=float(np.sort(x)[:int(np.ceil(.05*N))].mean()))
            result[str(family)]=dict(n=N,means=means,difference=diff,
                exact_multiple=int((q["exact_match"]>1).sum()),ambiguous=int((q["conflict"]>.1).sum()))
        groups[ch]=result
    save(plant.BASE/f"info_{tag}.npz",**pack)
    report("abc_"+tag,seed=plant.ROOTS[tag][0],groups=groups,source=plant.identity(),score=sha(Path(__file__)))
if __name__=="__main__":
    verify();plant.build()
    for tag in sys.argv[1:]:score(tag)
