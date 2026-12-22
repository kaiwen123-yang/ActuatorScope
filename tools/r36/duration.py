"""E18. Causal decision under unresolved force duration. Separate truth, estimator and criteria."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys
import torch as t
import latemove as fb, latedata as d, plantdata as pd, pulses as u, mechanics as m, coupled as c
import retest, faults, fresh, reliability as g
import synthetic
from scipy.linalg import expm

ROOT=RUN/"er/veto18"
ROOT.mkdir(exist_ok=True,parents=True)
SEED=366603
N=8192
NAMES=("blind","long","average","both","limited")
MODELS=("release3","plain3","fixed3","keep1")
def sig():return np.array([sha(Path(__file__)),*fb.signature()])

def block(j):
    dest=ROOT/f"{j:03d}.npz"
    version= sig()
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],version),"generation")
        return
    pd.SPLITS["load"]=(SEED,N)
    p,dr,hist,original,zero=pd.inputs("load",j)
    plan=d.plans(original,4)
    past,_,cut=pd.reference(p,dr,hist,plan,zero)
    quantum=np.array([.0005,.01])
    obs=np.rint(past/quantum)*quantum
    base,J=faults.history(p,hist)
    actual=p.copy()
    actual[:,[7,3]]*=1+dr
    def one(q):
        A=np.zeros((7,7));A[:6,:6]=synthetic.matrix(*q);A[3,6]=1/q[1]
        return expm(A*pd.STEP)[:5]
    P=np.stack([one(q) for q in actual])
    data={}
    for case in d.CASES:
        force=d.forcing(case)
        cols=[];measure=[]
        for sign in (-1,1):
            ext=np.tile(force*sign,(len(p),1))
            _,trace,_=pd.reference(p,dr,hist,plan,ext)
            err=trace[...,0]-plan[:,:1].repeat(4,2)
            peaks=np.abs(trace[...,1:]).max(2)
            costs=1000*np.sqrt((err**2).mean(2))+2*peaks.sum(2)
            cols.append(np.concatenate([costs[:,:,None],peaks],2))
            x=cut.copy()
            feed=[]
            for tick in range(4):
                for _ in range(pd.SAMPLES):
                    x=np.einsum("nij,nj->ni",P,np.column_stack([x,plan[:,0,tick],ext[:,tick]]))
                feed.append(x[:,[0,4]])
            feed=np.stack(feed,1)
            np.testing.assert_allclose(feed[:,:,1],trace[:,0,3:16:4,1],atol=1.e-10)
            measure.append(np.rint(feed/quantum)*quantum)
        data["truth_"+case]=np.stack(cols,1)
        data["obs_"+case]=np.stack(measure,1)
    np.testing.assert_array_equal(data["obs_short"],data["obs_expected"])
    np.testing.assert_array_equal(data["obs_none"],data["obs_late"])
    save(dest,p=p,hist=hist,base=base,J=J,clean=obs,plan=plan,**data,sig=version)

def load():
    values={}
    version=sig()
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],version),"shard")
            for k in a.files:
                if k!="sig":values.setdefault(k,[]).append(a[k])
    return {k:t.tensor(np.concatenate(v),device="cuda",dtype=t.float64) for k,v in values.items()}

def scenarios(base,step,obs):
    # Same one-template amplitude estimator and threshold as E17 for the pre-release prefix.
    starts,ends,penalty=fb.hypotheses(4,False,obs.device)
    scale=base.new_tensor([.001,.025])
    idx=4*t.arange(1,5,device=obs.device)
    a=(idx[None]-4*starts[:,None]).clamp_min(0)
    b=(idx[None]-4*ends[:,None]).clamp_min(0)
    X=((step[:,a,:2]-step[:,b,:2])/scale).flatten(2)
    e=((obs-base[:,None,:4])/scale).flatten(2)
    cross=t.bmm(e,X.transpose(1,2))
    norm=X.square().sum(-1)[:,None]+1.e-9
    coeff=(cross/norm).clamp(-.25,.25)
    choice=(2*cross*coeff-norm*coeff.square()-penalty).argmax(-1)
    estimate=coeff.gather(2,choice[:,:,None]).squeeze(-1)
    ts=t.arange(1,81,device=obs.device)
    def delayed(at):
        ids=(ts-4*at[:,:,None]).clamp_min(0)
        return step[t.arange(len(obs),device=obs.device)[:,None,None],ids]
    first=delayed(starts[choice])
    # Duration is counted from the fitted onset. Short hypotheses that have ended are allowed.
    return [(first-delayed(starts[choice]+n))*estimate[:,:,None,None] for n in (2,8)]

def select(price,peaks,blind):
    # price: [parent,observed sign realization,duration,action]. Each row uses its own measured history.
    k=blind[:,:,None,None].expand(-1,-1,2,1)
    gains=price.gather(3,k)-price
    lower=gains.amin(2)
    allowed=(peaks<=peaks.gather(3,k[...,None].expand(-1,-1,-1,1,2))).all(-1).all(2)
    def agree(pass_mask):
        score=lower.masked_fill(~pass_mask,-t.inf)
        y,j=score.max(2)
        return t.where(y>1.e-10,j,blind)
    actions=t.stack((blind,price[:,:,1].argmin(2),price.mean(2).argmin(2),
              agree(t.ones_like(allowed)),agree(allowed)),2)
    check((lower.gather(2,actions[:,:,3:])>=-1.e-10).all().item(),"predicted cost veto")
    check(allowed.gather(2,actions[:,:,4:]).all().item(),"predicted burden veto")
    return actions

def decide(z,base,step,plan,obs):
    blind=m.price(m.outcome(z,plan[:,0])).argmin(1)[:,None].expand(-1,2)
    costs=[];peaks=[]
    for change in scenarios(base,step,obs):
        y=z[:,None]+change[:,:,:, [2,1,3]][:,:,None]
        costs.append(u.scenario_cost(y,plan))
        peaks.append(y[...,1:].abs().amax(3))
    out=select(t.stack(costs,2),t.stack(peaks,2),blind)
    old,_=fb.pick(z,base,step,plan,obs,"ongoing")
    check(t.equal(out[:,:,1],old),"E17 long rule")
    return out

def metrics(truth,picks):
    a=truth.gather(2,picks[...,None].expand(-1,-1,-1,3))
    err=a[...,0]-truth[...,0].amin(2,keepdim=True)
    diff=a-a[:,:,:1]
    out=t.stack([err,a[...,1],a[...,2],(picks!=picks[:,:,:1]).double(),
        (diff[...,0]>1.e-8).double(),(diff[...,1]>1.e-8).double(),(diff[...,2]>1.e-8).double(),
        diff[...,1].clamp_min(0),diff[...,2].clamp_min(0)],-1)
    return out.cpu().numpy()

@t.inference_mode()
def run(s):
    check(s in SEEDS,"seed");c.setup(s)
    path=ROOT/f"results{s}.npz"
    code=sig()
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],code),"version");return
    a=load()
    nets={k:fresh.load_net(k,s,g.signature()) for k in ("ordinary","weighted","weighted_random")}
    vals={}
    for off in range(0,N,1024):
        batch={k:v[off:off+1024] for k,v in a.items()}
        est=retest.infer_all({k:batch[k] for k in ("p","hist","clean","J","base")},"clean",nets)
        for model in MODELS:
            plan=batch["plan"]
            z,base,step=fb.paths(batch["p"],est[model],batch["hist"],plan)
            choices={k:decide(z,base,step,plan,batch["obs_"+k]) for k in ("none","expected")}
            for case in d.CASES:
                which="expected" if case=="short" else "none" if case=="late" else case
                check(t.equal(batch["obs_"+case],batch["obs_"+which]),"matched prefix")
                vals.setdefault(case+"_"+model,[]).append(metrics(batch["truth_"+case],choices[which]))
        print("verified",s,off+1024,flush=True)
    save(path,sig=code,**{k:np.concatenate(v) for k,v in vals.items()})

def summarize(case):
    version=sig()
    with_files=[np.load(ROOT/f"results{s}.npz") for s in SEEDS]
    check(all(np.array_equal(a["sig"],version) for a in with_files),"score")
    table={};pairs={};signs={}
    for model in MODELS:
        x=np.stack([a[case+"_"+model] for a in with_files])
        check(x.shape==(3,N,2,5,9) and np.isfinite(x).all(),"shape")
        for j,p in enumerate(NAMES):
            label=model+"_"+p
            v=x[:,:,:,j]
            z=v.mean(2)
            table[label]=m.summarize(z)
            signs[label]=v.mean((0,1))[:,0].tolist()
            if model=="release3" and j>0:
                pairs[p+"_over_blind"]=c.compare(z,x[:,:,:,0].mean(2))
                if j>=3:pairs[p+"_over_long"]=c.compare(z,x[:,:,:,1].mean(2))
    return case,dict(table=table,pairs=pairs,means_by_sign=signs)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for i,_ in enumerate(pool.map(block,range(N//pd.BLOCK))):
                if (i+1)%16==0:print("shards",i+1,flush=True)
    elif sys.argv[1]=="score":
        with ProcessPoolExecutor(4) as pool:results=dict(pool.map(summarize,d.CASES))
        report("e18",results=results,parents=N,seed=SEED,columns=["regret","I_A","shaft_Nm","changed",
            "worse","more_I","more_shaft","positive_increase_A","positive_increase_Nm"])
    else:run(int(sys.argv[1]))
