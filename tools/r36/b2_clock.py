"""Learn to wait on a *currently* admissible control opportunity. No actual next-event field in features."""
from common import *
import b2_anticipate as future,b2_wait_data as wait,b2_belief as m,b2_plant as b,b2_valuebase as v,b2_data as data
from concurrent.futures import ThreadPoolExecutor
from torch import nn
import torch as t,torch.nn.functional as F
import sys,math
DIR=b.HOME/"arrival"
DIR.mkdir(exist_ok=True)
MODES=("joint","matched","plain","no_preview","no_policy")
STEPS=1536
def src():
    return [*m.source(),*future.src(),sha(Path(wait.__file__)),sha(Path(__file__))]
def encoder(name):
    return "matched" if name=="matched" else "joint"
def ids(name,s):
    return [*src(),name,str(s),sha(m.path(encoder(name),s))]
def take_action(a,idx):
    return a.gather(2,idx[...,None,None].expand(-1,-1,1,a.size(-1))).squeeze(2)
def collect(tag):
    def get(i):
        # Compute current eligibility from the current virtual responses, independently of any labels.
        with np.load(v.f.path(tag,i)) as h,np.load(v.virt.dest(tag,i,9)) as w:
            np.testing.assert_array_equal(h["sig"],v.f.stamp(tag,i))
            np.testing.assert_array_equal(w["sig"],[*v.virt.signature(),"9",sha(v.f.path(tag,i))])
            q=v.candidates(w["y"][...,:9].astype(float),h["default"].astype(int))["robust"]
            valid=(q[...,1:]<=1.e-8).all(-1)&(q[...,0]<-1.e-6)
            first=np.where(valid,q[...,0],np.inf).argmin(2)
            return np.where(valid.any(2),first+np.arange(12)[None]*5,-1)
    n=b.SPLITS['fit' if tag=='pair' else tag][1]
    with ThreadPoolExecutor(5) as pool:
        offer=np.concatenate(list(pool.map(get,range(0,n,32))))
    extra,error=future.read(tag)
    np.testing.assert_array_equal(offer>=0,extra[...,81]<0)
    check(error[0]<.01,"forecast")
    return offer,extra
def prefix(net,x,offer,extra,mode):
    # The conditional effect network supplies representations before its own final residual readout.
    chosen=offer.clamp_min(0)%5
    policy=x[-1]
    n=len(policy)
    tic=t.eye(12,device=policy.device).expand(n,-1,-1)
    proj=x[5]
    u=take_action(proj,chosen)
    baseline=take_action(proj,policy)
    val=t.cat([tic,x[1],u,u-baseline,extra.asinh()],-1)
    if mode=="plain":
        return val
    buf=[]
    token=net.residual.register_forward_pre_hook(lambda module,args:buf.append(args[0]))
    try:response,chance,sd=net(*x)
    finally:token.remove()
    check(len(buf)==1,"single feature tap")
    hidden=buf[0]
    y=take_action(hidden,chosen)
    change=y-take_action(hidden,policy)
    feat=t.cat([response.asinh(),chance.softmax(-1),F.softplus(sd).asinh()],-1)
    belief=t.cat([y,change,take_action(feat,chosen)],-1)
    if mode=="no_preview":
        val=t.cat([val[...,:-90],t.zeros_like(extra[...,:81]),val[...,-9:]],-1)
    return t.cat([val,belief],-1)
def erase(tag):
    raw=m.dataset(tag)
    raw.pop()
    # Sibling prefixes were externally controlled. Use only autonomous trajectories.
    if tag=="pair":raw=[x[::2].contiguous() for x in raw]
    info=collect(tag)
    sl=slice(None,None,2) if tag=="pair" else slice(None)
    return raw,t.as_tensor(info[0][sl],device="cuda"),t.as_tensor(info[1][sl],device="cuda")
@t.no_grad()
def compute(arr,mode,s):
    raw,offer,extra=arr
    net=m.frozen(encoder(mode),s) if mode!="plain" else None
    out=[]
    for i in range(0,len(offer),192):
        sl=slice(i,i+192)
        x=m.take(raw,sl)
        pred=prefix(net,x,offer[sl],extra[sl],mode)
        if not i:
            for cut in (0,5,9):
                z=[v.clone()for v in x];p=offer[sl].clone();w=extra[sl].clone()
                z[0][:,36+cut*2:]=8.
                for v1 in z[1:]:v1[:,cut+1:]=1
                p[:,cut+1:]=-1;w[:,cut+1:]=12.
                altered=prefix(net,z,p,w,mode)
                t.testing.assert_close(pred[:,:cut+1],altered[:,:cut+1],atol=3.e-5,rtol=1.e-5)
        out.append(pred)
    full=t.cat(out,0)
    check(bool(t.isfinite(full).all()),"features")
    return full
class Clock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.stack=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.18),
             nn.Linear(160,96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,21))
    def forward(self,x):return self.stack(x.clamp(-8.,8.))
def arrival(logit,eligible):
    # p = conditional probability of waiting. The unapplied probability mass returns to base control.
    waitprob=t.where(eligible,logit.sigmoid(),1.)
    survive=t.cumprod(t.cat([t.ones_like(waitprob[:,:1]),waitprob[:,:-1]],1),1)
    return survive*(1.-waitprob)
def objective(out,eligible,now,later,has,policy=True):
    weight=eligible.float()
    diff=later-now
    win=(diff[...,0]<-2.5e-8)&(diff[...,1:]<=0.).all(-1)
    def agg(x):return (weight*x).sum()/weight.sum().clamp(min=1.)
    p=F.binary_cross_entropy_with_logits
    # Supervised targets are directionally different: now vs no action, next vs now.
    cost=agg((out[...,:9]-now).square().mean(-1))+.7*agg((out[...,9:18]-diff).square().mean(-1))
    cost=cost+.3*agg(p(out[...,18],has.float(),reduction="none"))+.3*agg(p(out[...,19],win.float(),reduction="none"))
    q=out[...,20]-1.5
    cost=cost+.25*agg(p(q,win.float(),reduction="none"))
    if policy:
        mass=arrival(q,eligible)
        ref=arrival(t.full_like(q,-120.),eligible)
        # Both policies run on a common prefix up to their unique intervention.
        change=((mass-ref)[...,None]*now).sum(1)
        mean=change.mean(0)
        harm=change[:,1:].relu().amax(1).mean()
        cost=cost+2.*(mean[0]+.23*harm+1.8*mean[1:].relu().sum())
    return cost
def model_path(mode,s):return DIR/f"{mode}_{s}.pt"
def result_path(tag,mode,s):return DIR/f"{tag}_{mode}_{s}.npz"
def labels(offer):
    a,late,u,w=wait.get("pair")
    np.testing.assert_array_equal(a[::2],offer.cpu().numpy())
    unit=v.UNIT
    return [t.as_tensor(q[::2],device=offer.device,dtype=t.float32)for q in (u/unit,w/unit,late>=0)]
def fit(arr,target,mode,s):
    path=model_path(mode,s)
    signature=ids(mode,s)
    if path.exists():
        check(t.load(path,weights_only=True,map_location="cpu")["sig"]==signature,"source")
        return
    x=compute(arr,mode,s)
    m.old.setup(s,.16)
    tic=time.monotonic()
    available=arr[1]>=0
    risk=available.any(1)
    parents=t.where(risk)[0]
    check(len(parents)==6189,"train risk set")
    std,mu=t.std_mean(x[available],0)
    std=std.clamp_min(.05)
    X=(x-mu)/std
    net=Clock(x.size(-1)).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0007,fused=True,weight_decay=.04)
    rng=t.Generator(device="cuda").manual_seed(s+877)
    stat=[];curve=[]
    for j in range(STEPS):
        idx=parents[t.randint(len(parents),(160,),device="cuda",generator=rng)]
        opt.param_groups[0]["lr"]=.0007*min(1.,(j+1)/96)*(.05+.475*(1.+math.cos(math.pi*j/STEPS)))
        loss=objective(net(X[idx]),available[idx],*[z[idx] for z in target],policy=mode!="no_policy")
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        stat.append(t.stack([loss.detach(),grad]))
        if (j+1)%256==0:
            values=t.stack(stat);stat=[]
            check(bool(t.isfinite(values).all()),"train")
            curve.append([j+1,*values.mean(0).tolist()])
    check(ids(mode,s)==signature,"stable training")
    m.old.persist(path,dict(sig=signature,width=x.size(-1),model=net.state_dict(),curve=curve,std=std,mu=mu,
                 seed=s,steps=STEPS,mode=mode))
    print("trained",s,mode,x.shape,curve[-1],round(time.monotonic()-tic,2),flush=True)
def eval_ids(tag,mode,s):return [tag,*ids(mode,s),sha(model_path(mode,s))]
@t.no_grad()
def evaluate(arr,tag,mode,s):
    stamp=np.array(eval_ids(tag,mode,s))
    dest=result_path(tag,mode,s)
    if dest.exists():
        with np.load(dest) as u:np.testing.assert_array_equal(u["sig"],stamp)
        return
    model=t.load(model_path(mode,s),weights_only=True,map_location="cuda")
    check(model["sig"]==ids(mode,s) and model["steps"]==STEPS,"version")
    net=Clock(model["width"]).cuda().eval()
    net.load_state_dict(model["model"])
    x=compute(arr,mode,s)
    estimates=net((x-model["mu"])/model["std"])
    estimates[...,18:20]=estimates[...,18:20].sigmoid()
    estimates[...,20]=(estimates[...,20]-1.5).sigmoid()
    check(bool(t.isfinite(estimates).all()),"predictions")
    save(dest,sig=stamp,output=estimates.cpu().numpy(),offer=arr[1].cpu().numpy())
    print('estimated',s,mode,tag,flush=True)
def check_all():
    verify()
    rng=np.random.default_rng(173)
    ell=t.from_numpy(rng.normal(size=(21,12)))
    flag=t.from_numpy(rng.random((21,12))>.35)
    flag[0]=False
    prob=arrival(ell,flag)
    expected=t.zeros_like(prob)
    for i in range(21):
        alive=1.
        for k in range(12):
            if flag[i,k]:
                u=ell[i,k].sigmoid().item()
                expected[i,k]=alive*(1.-u)
                alive*=u
    t.testing.assert_close(expected,prob)
    np.testing.assert_allclose(arrival(t.full_like(ell,-120.),flag).sum(1),flag.any(1).double())
    y=t.randn(21,12,21,requires_grad=True)
    loss=objective(y,flag,t.randn(21,12,9),t.randn(21,12,9),flag)
    loss.backward()
    check(bool(t.isfinite(y.grad).all()) and not bool(y.grad[~flag].abs().any()),"mask")
    print("arrival tests passed")
def run(s,modes):
    verify();m.old.setup(s,.16)
    if any(not model_path(mode,s).exists() for mode in modes):
        arr=erase("pair");target=labels(arr[1])
        for mode in modes:fit(arr,target,mode,s)
        del arr,target
    for tag in ("dev","cal"):
        arr=erase(tag)
        for mode in modes:evaluate(arr,tag,mode,s)
        del arr
if __name__=="__main__":
    if sys.argv[1]=="check":check_all()
    else:run(int(sys.argv[1]),sys.argv[2:] or MODES)
