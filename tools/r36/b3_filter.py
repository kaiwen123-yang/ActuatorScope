"""Common closed-loop controller for physical and learned continuous proposals.
The fit of the remaining coordinates and the virtual continuation are the same for every estimator."""
from common import *
import b3_stream as stream,b3_field as m,b3_frontier as hard,b3_roll as flow
import b2_cuda as gpu,b2_fork as f,b2_plant as b,b2_data as data
import torch as t,sys,math
ROOT=b.HOME/"updated"
ROOT.mkdir(exist_ok=True)
PHYSICAL=("profile","tempered","direct","prior")
def source():
    return [*stream.src(),*hard.src(),sha(Path(__file__))]
def load(name,seeds):
    check(name in PHYSICAL or name in m.MODES,"estimator")
    return [] if name in PHYSICAL else [m.ready(name,s)for s in seeds]
def law(models,method,inputs,pr,di,k):
    if method in PHYSICAL:
        score={"prior":0.*pr,"profile":pr,"tempered":pr*.25,"direct":di}[method]
        p=(m.raw_prior(inputs[3]).log()-.5*score).softmax(-1)
        mu=p.new_zeros(len(p),60,2)
        return p,mu,mu[:,:,0],p.new_zeros(len(p),3)
    rows=[]
    for model in models:
        mass,tilt,rank=model(*inputs)
        a=mass[:,k];h=tilt[:,k]
        rows.append([a,a[...,None]*h,a*h.prod(2),rank[:,k].softmax(-1)])
    p,u,c,rc=[t.stack(items).mean(0)for items in zip(*rows)]
    return p,u/p[:,:,None].clamp_min(1.e-12),c/p.clamp_min(1.e-12),rc
def inverse(x,r):
    return (2.*x)/((1.-r)+((1.-r).square()+4.*x*r).clamp_min(0.).sqrt()).clamp_min(.0001)
def instantiate(p,h,c,width,salt=0):
    # Equal-weight stratified joint mixture. Preserve the within-cell level-rate covariance across seeds.
    u=t.arange(width,device=p.device,dtype=p.dtype)[None]
    quantile=(u+.5)/width
    boundaries=p.cumsum(-1)
    idx=(quantile[:,:,None]>=boundaries[:,None]).long().sum(2).clamp(max=59)
    select=lambda a:a.gather(1,idx)
    ul=((quantile-select(boundaries-p))/select(p).clamp_min(1.e-12)).clamp(0.,1.)
    phase=((u+.5)*.61803398875+.173+.381966*salt)%1.
    t0=select(h[:,:,0])
    lev=inverse(ul,t0)
    signed=2.*lev-1.
    t1=(select(h[:,:,1])+select(c)*signed)/(1.+t0*signed).clamp_min(.04)
    rate=inverse(phase,t1.clamp(-.95,.95))
    a=((idx%12+lev)/6.-1.).clamp(-1.,1.)
    j=idx//12
    r=t.where(j<2,-1.+.39*(j+rate),t.where(j==2,0.,.22+.39*(j-3+rate)))
    return t.stack([a,r.clamp(-1.,1.)],2)
def menu_score(q,orig,kind):
    effect=flow.relative(q,orig)
    if kind=="avg":return effect.mean(1)
    if kind=="robust":return effect.amax(1)
    raise ValueError(kind)
class Update:
    def __init__(self,method,models,width,kind,frozen,salt=0):
        self.method,self.models=method,models
        self.width,self.kind,self.frozen,self.salt=width,kind,frozen,salt
        self.filter=stream.Track()
        self.traces=[]
    def proposal(self,ctx,z,k):
        inputs,pr,di=self.filter.add(ctx,z,k)
        density=law(self.models,self.method,inputs,pr,di,k)
        if not k or not self.frozen:self.held=density
        p,eta,c,rc=self.held
        samples=instantiate(p,eta,c,self.width,self.salt)
        worlds=z[:,None].expand(-1,self.width,-1).clone().contiguous()
        worlds[:,:,2]=samples[:,:,0]
        worlds[:,:,13]=samples[:,:,1]
        state,h=gpu.advance(ctx["d"],worlds,ctx["c"],end=360+20*k,reference=ctx["reference"])
        # Unlike exact sections, shifted particles can have nonzero innovations. Quantify and retain them.
        sigma=(ctx["sd"].square()+z.new_tensor(b.QUANT).square()/12.).sqrt()
        err=((h-ctx["y"][:,None])/sigma[:,None,None]).square().mean((2,3)).sqrt()
        self.traces.append(t.cat([p[:,:,None].sum(1),p[:,24:36].sum(1,keepdim=True),rc,
                                  samples.mean(1),samples.std(1,correction=0),err.mean(1,keepdim=True),
                                  err.amax(1,keepdim=True)],1))
        return worlds,state,p
    def __call__(self,ctx,z,k,orig,method):
        worlds,state,p=self.proposal(ctx,z,k)
        values,_=flow.run_virtual(ctx,z,k,worlds,state)
        choice=menu_score(values,orig,self.kind)
        # Here err records normalization error. Innovations are retained in the trace.
        return flow.elect(choice,orig),choice,1./p.square().sum(1),(p.sum(1)-1.).abs()
def name(method,kind,width,frozen,seed,salt=0):
    return f"{method}_{kind}_{width}_{frozen}_{seed}_{salt}"
def path(tag,i,label):return ROOT/f"{tag}_{label}_{i:05d}.npz"
def sig(tag,i,label,method,seeds):
    return np.array([*source(),*f.stamp(tag,i),label,*([sha(m.path(method,s)) for s in seeds]if method in m.MODES else [])])
def seedset(seed):return data.SEEDS if seed==0 else (seed,)
@t.inference_mode()
def batch(tag,method,kind,width,frozen,seed,start,end,stride,combine,salt=0):
    verify();m.base.old.setup(4101,.185)
    check(tag in ("pilot","dev","cal") and 0<=start<end<=b.SPLITS[tag][1],"development")
    check(width in (8,16,32) and seed in (0,*data.SEEDS) and frozen in (0,1) and 1<=combine<=4 and stride%32==0,"setting")
    tic=time.monotonic();jobs=[];seeds=seedset(seed)
    label=name(method,kind,width,frozen,seed,salt)
    nets=load(method,seeds)
    for i in range(start,end,stride):
        item=path(tag,i,label)
        if item.exists():
            with np.load(item) as q:np.testing.assert_array_equal(q["sig"],sig(tag,i,label,method,seeds))
        else:jobs.append(i)
    for j in range(0,len(jobs),combine):
        items=jobs[j:j+combine]
        inputs=tuple(np.concatenate(row) for row in zip(*[f.inputs(tag,i) for i in items]))
        policy=Update(method,nets,width,kind,frozen,salt)
        out=flow.live(inputs,method,policy=policy)
        out["normalization_error"]=out.pop("err")
        out["effective_cells"]=out.pop("active")
        out["distribution"]=t.stack(policy.traces,1).cpu().numpy()
        check(np.isfinite(out["distribution"]).all(),"trace")
        if frozen:
            x=out["distribution"][:,:,:9]
            np.testing.assert_array_equal(x,np.broadcast_to(x[:,:1],x.shape))
        for h,i in enumerate(items):
            save(path(tag,i,label),sig=sig(tag,i,label,method,seeds),**{key:x[h*192:(h+1)*192]for key,x in out.items()})
        print(tag,label,items,round(time.monotonic()-tic,2),round(float(out["truth"][:,0].mean()),4),
              t.cuda.max_memory_allocated()//2**20,flush=True)
@t.inference_mode()
def test():
    verify();m.base.old.setup(4101,.16)
    raw=m.dataset("dev",smoke=True)
    net=m.ready("joint",4101)
    x=m.base.take(raw,slice(None))
    p,mu,r=net(*x[:4]);k=5
    y=instantiate(p[:,k],mu[:,k],mu[:,k].prod(2),128)
    z=m.draw(p[:,k],mu[:,k],128)
    t.testing.assert_close(y,z,rtol=1.e-6,atol=2.e-6)
    # Check the first two mixed moments of a two-member conditional distribution.
    p=t.zeros((1,60),device="cuda");p[:,10]=1.
    h=t.zeros((1,60,2),device="cuda")
    for sign in (-1.,1.):
        c=sign*t.ones_like(p)*.81
        q=instantiate(p,h,c,4096)
        obs=q-q.new_tensor(m.basis.GRID[10])
        t.testing.assert_close(obs.mean(1),t.zeros_like(obs[:,0]),atol=.0003,rtol=0.)
        expected=sign*.81*(1./6.)*.39/36.
        check(abs(float(obs.prod(-1).mean())-expected)<.00002,"ensemble covariance")
    print("stream distribution checks passed")
if __name__=="__main__":
    if sys.argv[1]=="test":test()
    else:batch(*sys.argv[1:4],*map(int,sys.argv[4:]))
