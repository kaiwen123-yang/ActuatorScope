"""E19. Hold the first 40 ms fixed. Stress the predeclared E18 rules across a duration grid."""
from common import *
import torch as t
import duration as d, latemove as fb, mechanics as m, pulses as u, retest, reliability, fresh, coupled as c
import plantdata as pd, synthetic, sys
from scipy.linalg import expm
from concurrent.futures import ProcessPoolExecutor
ROOT=RUN/"er/grid19"
ROOT.mkdir(exist_ok=True,parents=True)
DUR=tuple(range(1,13))
NAMES=(*d.NAMES,"grid","grid_limited")
def sig():return np.array([sha(Path(__file__)),*d.sig()])

def block(j):
    dest=ROOT/f"{j:03d}.npz"
    v=sig()
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],v),"grid")
        return
    pd.SPLITS["load"]=(d.SEED,d.N)
    p,x,h,original,no=pd.inputs("load",j)
    plan=d.d.plans(original,4)
    _,base,_=pd.reference(p,x,h,plan,no)
    actual=p.copy()
    actual[:,[7,3]]*=1+x
    def system(row):
        a=np.zeros((7,7));a[:6,:6]=synthetic.matrix(*row);a[3,6]=1/row[1]
        return expm(pd.STEP*a)[:5]
    P=np.stack([system(row) for row in actual])
    z=np.zeros((len(p),5))
    step=[np.zeros((len(p),3))]
    for k in range(80):
        z=np.einsum("nij,nj->ni",P[:,:,:5],z)+P[:,:,6]*.19
        tau=actual[:,2]*(z[:,0]-z[:,2])+actual[:,3]*(z[:,1]-z[:,3])
        step.append(np.stack([z[:,2],z[:,4],tau],1))
    step=np.stack(step,1)
    tick=np.arange(1,81)
    values=[]
    for dur in DUR:
        dz=step[:,np.maximum(0,tick-12)]-step[:,np.maximum(0,tick-12-4*dur)]
        y=base[:,None]+np.array([-1.,1.])[None,:,None,None,None]*dz[:,None,None]
        if j==0:
            ext=no[:4].copy();ext[:,3:3+dur]=.19
            ref=pd.reference(p[:4],x[:4],h[:4],plan[:4],ext)[1]
            np.testing.assert_allclose(y[:4,1],ref,atol=1e-10,rtol=1e-10)
        q=y[...,0]-plan[:,None,:1,:].repeat(4,axis=-1)
        peak=np.abs(y[...,1:]).max(3)
        price=1e3*np.sqrt((q*q).mean(3))+2*peak.sum(-1)
        values.append(np.concatenate([price[...,None],peak],3))
    truth=np.stack(values,2)
    with np.load(d.ROOT/dest.name) as ref:
        check(np.array_equal(ref["sig"],v[1:]),"E18")
        np.testing.assert_allclose(truth[:,:,1],ref["truth_short"],atol=1.e-9)
        np.testing.assert_allclose(truth[:,:,7],ref["truth_expected"],atol=1.e-9)
    save(dest,truth=truth,sig=v)

def grid(base,step,obs):
    starts,ends,penalty=fb.hypotheses(4,False,obs.device)
    scale=base.new_tensor([.001,.025])
    tick=4*t.arange(1,5,device=obs.device)
    a=(tick[None]-4*starts[:,None]).clamp_min(0)
    b=(tick[None]-4*ends[:,None]).clamp_min(0)
    X=((step[:,a,:2]-step[:,b,:2])/scale).flatten(2)
    e=((obs-base[:,None,:4])/scale).flatten(2)
    cross=e@X.transpose(1,2)
    norm=X.square().sum(-1)[:,None]+1.e-9
    coeff=(cross/norm).clamp(-.25,.25)
    best=(2*cross*coeff-norm*coeff.square()-penalty).argmax(-1)
    amp=coeff.gather(2,best[:,:,None]).squeeze(2)
    ts=t.arange(1,81,device=obs.device)
    def lag(at):
        index=(ts-4*at[:,:,None]).clamp_min(0)
        return step[t.arange(len(obs),device=obs.device)[:,None,None],index]
    first=lag(starts[best])
    for dur in DUR:yield (first-lag(starts[best]+dur))*amp[:,:,None,None]

def choose(data,params):
    plan=data["plan"]
    z,base,step=fb.paths(data["p"],params,data["hist"],plan)
    feedback=data["obs_expected"]
    old=d.decide(z,base,step,plan,feedback)
    costs=[];peaks=[]
    for x in grid(base,step,feedback):
        trace=z[:,None]+x[:,:,:, [2,1,3]][:,:,None]
        costs.append(u.scenario_cost(trace,plan))
        peaks.append(trace[...,1:].abs().amax(3))
    price=t.stack(costs,2);pk=t.stack(peaks,2)
    ref=old[:,:,0,None,None].expand(-1,-1,len(DUR),1)
    margin=(price.gather(3,ref)-price).amin(2)
    allowed=(pk<=pk.gather(3,ref[...,None].expand(-1,-1,-1,1,2))).all(-1).all(2)
    def robust(ms):
        v,i=ms.max(-1)
        return t.where(v>1.e-10,i,old[:,:,0])
    return t.cat([old,robust(margin)[:,:,None],robust(margin.masked_fill(~allowed,-t.inf))[:,:,None]],2)

@t.inference_mode()
def run(s):
    c.setup(s)
    code=sig()
    a=d.load()
    src=np.load(d.ROOT/f"results{s}.npz")
    check(np.array_equal(src["sig"],code[1:]),"E18 rows")
    truth=[]
    for j in range(d.N//pd.BLOCK):
        with np.load(ROOT/f"{j:03d}.npz") as obj:
            check(np.array_equal(obj["sig"],code),"grid")
            truth.append(obj["truth"])
    truth=t.tensor(np.concatenate(truth),device="cuda")
    nets={k:fresh.load_net(k,s,reliability.signature()) for k in ("ordinary","weighted","weighted_random")}
    decisions=[]
    for off in range(0,d.N,1024):
        data={k:v[off:off+1024] for k,v in a.items() if k in ("p","hist","base","J","clean","obs_expected","plan")}
        params=retest.infer_all(data,"clean",nets)["release3"]
        decisions.append(choose(data,params))
    chosen=t.cat(decisions)
    vals={};diff=0.
    for j,dur in enumerate(DUR):
        arr=d.metrics(truth[:,:,j],chosen)
        if dur in (2,8):
            old=src["short_release3" if dur==2 else "expected_release3"]
            diff=max(diff,float(np.abs(arr[:,:,:5]-old).max()))
            check(diff<1.e-7,"endpoint")
        vals[f"ms{dur*10}"]=arr
    save(ROOT/f"results{s}.npz",sig=code,gap=np.array(diff),**vals)
    print("matched",s,diff,flush=True)

def summary():
    code=sig()
    files=[np.load(ROOT/f"results{s}.npz") for s in SEEDS]
    check(all(np.array_equal(a["sig"],code) for a in files),"metrics")
    table={};flags=None
    for dur in DUR:
        key="ms"+str(10*dur)
        x=np.stack([f[key] for f in files])
        check(x.shape==(3,d.N,2,7,9) and np.isfinite(x).all(),"shape")
        table[key]={}
        for j,name in enumerate(NAMES):
            v=x[:,:,:,j]
            z=v.mean(2).mean(0)
            delta=z[:,0]-x[:,:,:,0,0].mean((0,2))
            table[key][name]=dict(means=z.mean(0).tolist(),tail=float(np.sort(z[:,0])[-410:].mean()),
                    better=int((delta< -1e-8).sum()),worse=int((delta>1e-8).sum()))
        failed=(x[:,:,:,:,4:7]>0).any((0,2))
        flags=failed if flags is None else flags|failed
    report("e19",seed=d.SEED,parents=d.N,results=table,maxgap=max(float(v["gap"]) for v in files),
       columns=["regret","I_A","shaft_Nm","changed","worse","more_I","more_shaft","positive_increase_A","positive_increase_Nm"],
       any_event_counts={name:flags[:,i].sum(0).tolist() for i,name in enumerate(NAMES)})
if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for i,_ in enumerate(pool.map(block,range(d.N//pd.BLOCK))):
                if (i+1)%16==0:print("blocks",i+1,flush=True)
    elif sys.argv[1]=="score":summary()
    else:run(int(sys.argv[1]))
