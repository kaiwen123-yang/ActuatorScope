"""Independent operator support and regret audit; no learning from test profiles."""
from common import *
import p19_bench as sim
import p19_reference as ref
import sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
DIR=RUN/"dr/d5"
DIR.mkdir(parents=True,exist_ok=True)
SIZE=2048
W=128

def inputs(tag,start):
    rngseed=362010 if tag=="standard" else 362011
    sim.SEEDS["dev"]=(rngseed,SIZE)
    raw=sim.batch("dev",start)
    take=8*np.arange(32)+((start+np.arange(32))//4)%8
    u,p,m,e,goal=[raw[k][take].copy() for k in ("u","params","mech","external","ref")]
    if tag=="offset":
        p[:,4]*=1.65;m[:,:2]*=1.4
        e[:,277:339]+=.23*np.where(np.arange(32)%2,1.,-1.)[:,None]
    rng=np.random.default_rng([rngseed,start])
    pre=u[:,:1]+rng.uniform(.035,.18,(32,1))*np.sin(np.arange(400)[None]*rng.uniform(.01,.055,(32,1)))
    u=u[:,::20];plan=goal[:,::20]
    h=np.c_[pre,u.repeat(20,1)]
    tr,z,_=sim.rollout(ref.build(RUN/"tmp/phys",True),sim.initial(h),p,m,np.c_[np.zeros_like(pre),e[:,:240]],
                      h[:,None],np.zeros((32,1)),64)
    obs=np.concatenate([tr[:,0,420:640:20][:,:,[0,2]],z[:,0][:,None,[0,4]]],1)
    step=np.deg2rad(.1);ang=np.round(obs[:,:,0]/step)*step;amps=np.round(obs[:,:,1]*100)/100
    delta=lambda t:np.diff(t,axis=1,prepend=t[:,:1])
    x=np.stack([delta(ang),u-ang,delta(u),amps,delta(amps),ang-ang[:,-1:],np.tile([0]+[.02]*11,(32,1))],2)
    truth,_=outcomes(z[:,0],p,m,e[:,240:],plan,64)
    return x,plan-ang[:,-1:],truth

def outcomes(z,p,m,e,plan,steps):
    refplan=plan.repeat(20,1)
    plans=np.repeat(refplan[:,None],3,1)
    plans[:,:,:20]+=np.array([0.,-.02,.02])[None,:,None]
    tr,_,_=sim.rollout(ref.build(RUN/"tmp/phys",True),z,p,m,e,plans,np.zeros((len(p),3)),steps)
    r=1.e3*np.sqrt(np.mean((tr[...,4]-refplan[:,None])**2,2))
    return np.stack([r,abs(tr[...,2]).max(2),abs(tr[...,3]).max(2)],2),tr

@lru_cache(None)
def hypotheses():
    sim.SEEDS["dev"]=(362012,W)
    members=[sim.design("dev",i) for i in range(W)]
    # The operator library knows the P19 family, but sees neither a parent key nor the actual load.
    p=np.array([r["params"][(i//32)%4] for i,r in enumerate(members)])
    m=np.array([r["mech"] for r in members])
    return p,m

def prior(x,plan,steps=8):
    a=x[:,:,5];u=a+x[:,:,1];i=x[:,:,3]
    n=len(x)
    p,m=[np.tile(v,(n,1)) for v in hypotheses()]
    p0=sim.initial(u).repeat(W,0);p0[:,0]=p0[:,2]=np.repeat(a[:,0],W);p0[:,4]=np.repeat(i[:,0],W)
    h=u[:,1:].repeat(20,axis=1).repeat(W,0)
    tr,z,_=sim.rollout(ref.build(RUN/"tmp/phys",True),p0,p,m,np.zeros_like(h),h[:,None],np.zeros((len(p),1)),steps)
    signal=np.concatenate([tr[:,0,20:220:20][:,:,[0,2]],z[:,0][:,None,[0,4]]],1).reshape(n,W,11,2)
    resid=(signal-np.stack([a[:,1:],i[:,1:]],2)[:,None])/[.004,.08]
    ll=-.65*np.log1p(np.square(resid).sum(3)).sum(2)
    val,_=outcomes(z[:,0],p,m,np.zeros((n*W,200)),plan.repeat(W,0),steps)
    return ll,val.reshape(n,W,3,3)

def block(job):
    tag,start=job
    path=DIR/f"{tag}_{start:04d}.npz"
    if path.exists():
        with np.load(path) as a:check(a["code"].item()==sha(Path(__file__)),"cache")
        return
    x,r,y=inputs(tag,start)
    ll,values=prior(x,r)
    gap=np.zeros(3)
    if start==0:
        l2,v2=prior(x[:2],r[:2],64)
        gap=np.abs(v2-values[:2]).max((0,1,2))
        check(np.isfinite(l2).all(),"substep consistency")
    save(path,code=np.array(sha(Path(__file__))),x=x,r=r,y=y,ll=ll,v=values,gap=gap)

def make():
    ref.build(RUN/"tmp/phys",True)
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as ex:
        for j,_ in enumerate(ex.map(block,[(tag,start) for start in range(0,SIZE,32) for tag in ("standard","offset")])):
            if j%16==15:print("RK4",j+1,flush=True)

def score():
    import torch as th
    import worlds as w
    P,par=w.param_bank(W)
    out={}
    for tag in ("standard","offset"):
        blocks=[]
        for j in range(0,SIZE,32):
            with np.load(DIR/f"{tag}_{j:04d}.npz") as a:
                check(a["code"].item()==sha(Path(__file__)),"source")
                if j==0:gap=a["gap"].tolist()
                blocks.append(tuple(a[k] for k in ("x","r","y","ll","v")))
        x,refplan,y,ll,vals=[np.concatenate(b) for b in zip(*blocks)]
        raw=[];log=[]
        for i in range(0,SIZE,256):
            cut,prev,p,er,_=w.encode(w.gpu(x[i:i+256]),P,par)
            raw.append(w.outcomes(cut,prev,w.gpu(refplan[i:i+256]).T,P,par).cpu().numpy())
            log.append((-.65*th.log1p(er.square().sum(-1))).sum(1).cpu().numpy())
        a=np.concatenate(raw);lp=np.vstack(log)
        row={};details={}
        for name,data,likes in [("S",a,lp),("mix",np.concatenate([a[:,::2],vals[:,:64]],1),np.c_[lp[:,::2],ll[:,:64]]),
                     ("mix2",np.concatenate([a[:,1::2],vals[:,64:]],1),np.c_[lp[:,1::2],ll[:,64:]]),("P19",vals,ll)]:
            check(data.shape==(SIZE,W,3,3) and np.isfinite(data).all(),"bank")
            wt=np.exp(likes-likes.max(1,keepdims=True));wt/=wt.sum(1,keepdims=True)
            pred=np.einsum("nw,nwad->nad",wt,data);cost=lambda t:t[...,0]+2*t[...,1]+2*t[...,2]
            b=cost(y);cc=cost(pred);pick=cc.argmin(1);ids=np.arange(SIZE)
            reg=b[ids,pick]-b.min(1);miss=y[ids,pick,2]-pred[ids,pick,2]
            ceiling=data[...,2].max(1)
            forced=(y[:,:,2]-ceiling>.1).all(1)
            details[name]=np.stack([reg,miss,forced,pick],1)
            row[name]=dict(regret=float(reg.mean()),mean_net_gain=float((b[:,0]-b[ids,pick]).mean()),
                under_chosen=int((miss>.1).sum()),peak_under_mae=float(np.maximum(miss,0).mean()),unavoidable=int(forced.sum()),
                upper_miss_fraction=float((y[:,:,2]>ceiling).mean()),ess=float((1/(wt**2).sum(1)).mean()),
                tail=float(np.sort(reg)[-103:].mean()))
        for k in ("mix","mix2","P19"):
            d=details[k]-details["S"]
            rng=np.random.default_rng(362013)
            row[k]["regret_delta_ci"]=np.quantile(np.concatenate([d[rng.integers(SIZE,size=(100,SIZE)),0].mean(1) for _ in range(100)]),[.025,.975]).tolist()
        save(DIR/(tag+".npz"),**details)
        out[tag]=dict(integration_differences=gap,methods=row)
    report("d5",parents_per_group=SIZE,worlds=W,splits=out)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":make()
    else:score()
