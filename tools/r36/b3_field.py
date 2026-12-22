"""Conditional density for level and rate with an explicit stationary atom and within-cell generation."""
from common import *
import b3_basis as basis,b3_geometry as g,b2_belief as base,b2_plant as b,b2_data as data,b2_fork as f
from concurrent.futures import ThreadPoolExecutor
from torch import nn
from torch.nn import functional as F
import math,sys,torch as t
ROOT=b.HOME/"laws"
ROOT.mkdir(exist_ok=True)
MODES=("joint","matched","likelihood","effect","no_cells","wrong","static","gru")
STEPS=6144
BATCH=20
D=base.W
FIELDS=4
def source():return [*basis.src(),sha(Path(base.__file__)),sha(Path(__file__))]
def history(c,y):
    dy=np.diff(y,axis=1,prepend=y[:,:1]);dc=np.diff(c,axis=1,prepend=c[:,:1])
    return np.concatenate([y/[.07,1.],dy/[.012,.25],c[...,None]/.07,dc[...,None]/.04,
                           (c-y[...,0])[...,None]/.03,np.abs(y[...,1:2])],2)
def descriptors(d,sd,z,x,info,error):
    # x: reconstructed state, never the simulator state. No intended or actual future command is used.
    const=d/np.array([.0012,.006,125.,.28,.65,22.,.18,1100.,240.,2.5,.08,3.,1.])
    units=np.array([.06,1.,.06,1.,1.,.06,1.])
    return np.column_stack([const,sd/[.001,.03],z,x[:,:7]/units,info/[360.,360.,40.],error])
def encoding(level,slope):
    u=np.clip((level+1.)*6.,0.,12.-1.e-8)
    a=u.astype(int)
    active=np.abs(slope)>.001
    check((~active|((np.abs(slope)>=.22-1e-6)&(np.abs(slope)<=1.000001))).all(),"slope support")
    neg=slope<0
    local=np.where(neg,slope+1.,slope-.22)/.39
    local=np.where(active,np.clip(local,0.,2.-1.e-8),0.)
    branch=np.where(active,np.where(neg,0,3)+local.astype(int),2)
    ids=branch*12+a
    return np.stack([ids,u-a,local-local.astype(int),active.astype(float)],-1)
def slice_data(job):
    tag,i=job
    d,ztrue,ref,sd,eps,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i)) as q,np.load(basis.path(tag,i)) as v,np.load(g.path(tag,i)) as pr:
        np.testing.assert_array_equal(q["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(v["sig"],basis.stamp(tag,i))
        np.testing.assert_array_equal(pr["sig"],g.sig(tag,i))
        y=q["measured"];n=len(y)
        c=ref.copy();offset=step.astype('f')[:,None]*np.array([0.,-1.,1.,-2.,2.])[q["actions"]]
        c[:,36:]+=offset.repeat(2,1)
        traces=history(c,y)
        r=v["fit_error"];latest=r[np.arange(n)[:,None],np.arange(12),35+np.arange(12)*2]
        event=descriptors(d.repeat(12,0),sd.repeat(12,0),q["estimate"].reshape(-1,16),
               q["fitted"].reshape(-1,19),pr["detail"].reshape(-1,3),latest.reshape(-1,2)).reshape(n,12,-1)
        labels=encoding(ztrue[:,2],ztrue[:,13])
        density_inputs=(traces,event,v["sensor"],d[:,12])
        # Reference plans, latent variables and all unobserved outcomes remain on the label side.
        check(event.shape==(n,12,43) and traces.shape==(n,60,8),"features")
        return (*density_inputs,labels,pr["hidden_dim"],v["effect"][:,:,:60],v["target"])
def dataset(tag,device="cuda",smoke=False,include_labels=True):
    n=64 if tag=="pair" else 192
    size=32 if smoke else b.SPLITS["fit" if tag=="pair" else tag][1]
    tasks=[(tag,i)for i in range(0,size,32)]
    with ThreadPoolExecutor(4) as pool:
        buf=[]
        for j,pack in enumerate(pool.map(slice_data,tasks)):
            if not include_labels:pack=pack[:FIELDS]
            if not buf:
                buf=[t.empty((len(tasks)*n,*x.shape[1:]),device=device,
                    dtype=t.float16 if k in (2,6) else t.float32)for k,x in enumerate(pack)]
            for a,x in zip(buf,pack):
                check(np.isfinite(x).all(),"finite")
                a[j*n:(j+1)*n].copy_(t.from_numpy(np.ascontiguousarray(x)))
    return buf
def raw_prior(stream):
    active=t.where(stream[:,None]>.5,1.,.4)
    rate=active.expand(-1,5).clone()/4.
    rate[:,2]=1.-active[:,0]
    return rate.repeat_interleave(12,dim=-1)/12.
def terms(prob,tilt,labels):
    index=labels[:,0].long()
    rows=t.arange(len(prob),device=prob.device)
    p=prob[rows,:,index].clamp_min(1.e-12)
    mu=tilt[rows,:,index]
    position=2*labels[:,None,1:3]-1.
    shape=t.log1p(mu*position)
    return -p.log()-shape[...,0]-shape[...,1]*labels[:,None,3]
def draw(prob,tilt,width,offset=.5,phase=.173):
    # Continuous mixture, stratified CDF transform. Within a bin f(v) = 1 + eta (2 v - 1).
    n=prob.shape[0]
    check(prob.shape==(n,60) and tilt.shape==(n,60,2) and 0<offset<1,"law")
    x=t.arange(width,device=prob.device,dtype=prob.dtype)[None]+offset
    frac=x/width
    cdf=prob.cumsum(-1)
    cell=(frac[:,:,None]>=cdf[:,None]).long().sum(2).clamp(max=59)
    a=prob.gather(1,cell)
    ul=((frac-(cdf-prob).gather(1,cell))/a.clamp_min(1e-10)).clamp(0,1)
    us=(x*.61803398875+phase)%1.
    point=t.stack([ul,us.expand_as(ul)],2)
    eta=tilt.gather(1,cell[...,None].expand(-1,-1,2))
    value=(2*point)/((1.-eta)+((1.-eta).square()+4*eta*point).clamp_min(0.).sqrt()).clamp_min(.0001)
    level=(cell%12+value[...,0])/6.-1.
    j=cell//12
    slope=t.where(j<2,-1.+.39*(j+value[...,1]),t.where(j==2,0.,.22+.39*(j-3+value[...,1])))
    return t.stack([level,slope],-1)
class Law(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in MODES,"family")
        self.mode=mode
        self.tokens=nn.Linear(8,D)
        self.times=nn.Parameter(t.randn(60,D)*.02)
        self.encoder=nn.GRU(D,D,3,batch_first=True) if mode=="gru" else nn.Sequential(*[base.Encoder()for _ in range(3)])
        self.location=nn.Sequential(nn.LayerNorm(D+43),base.stack(D+43,160,D))
        self.register_buffer("nodes",t.tensor(basis.GRID,dtype=t.float32))
        self.cell=base.stack(5,48,48)
        self.cause=base.stack(8,48,48)
        self.tap=nn.Linear(D,32)
        self.sign=base.stack(6,32,32)
        self.time_id=nn.Parameter(.03*t.randn(5,32))
        self.query=nn.Linear(D+48,32)
        self.condition=nn.Linear(D,48)
        self.signal=nn.Sequential(nn.LayerNorm(48+32),base.stack(48+32,96,64))
        self.innovation=base.stack(128,96,64)
        self.density=base.stack(64,48,3)
        self.rank=base.stack(D+64,96,3)
        nn.init.zeros_(self.density[-1].bias)
        nn.init.normal_(self.density[-1].weight,0.,.02)
    def forward(self,obs,event,sensor,stream):
        n,L=event.shape[:2]
        seq=self.encoder(self.tokens(obs)+self.times)
        if self.mode=="gru":seq=seq[0]
        # Endpoints of the calibration, reset, task-past and latest-reception segments.
        k=35+t.arange(12,device=seq.device)*2
        ids=t.stack([k*0+11,k*0+23,k*0+35,(k-2).clamp_min(35),k],1)
        end=seq[:,k]
        h=self.location(t.cat([end,event],2))
        segments=seq[:,ids]
        if self.mode=="no_cells":sensor=sensor.mean(2,keepdim=True).expand_as(sensor)
        if self.mode=="wrong":sensor=sensor.roll(7,2)
        if self.mode=="matched":segments=end[:,:,None].expand_as(segments)
        if self.mode=="static":segments=segments.detach()*0.
        signal=sensor[...,:30].reshape(n,L,60,3,2,5).permute(0,1,2,5,3,4).reshape(n,L,60,5,6)
        # The hidden sensor segment and local signed agreement refer to the same past interval.
        token=self.sign(signal)+self.time_id+self.tap(segments)[:,:,None]
        grid=self.cell(t.cat([self.nodes,self.nodes.square(),(self.nodes[:,1:2]==0.).float()],1))
        e=self.cause(sensor[...,30:])+grid[None,None]
        q=self.query(t.cat([h[:,:,None].expand(-1,-1,60,-1),e],3))
        a=((q[:,:,:,None]*token).sum(-1)/math.sqrt(32.)).softmax(-1)
        read=(token*a[...,None]).sum(3)
        x=self.signal(t.cat([e+self.condition(h)[:,:,None],read],-1))
        # Causal evidence revision. Each block uses the previous and present local descriptions only.
        previous=t.cat([t.zeros_like(x[:,:1]),x[:,:-1]],1)
        if self.mode=="static":previous=t.zeros_like(previous)
        code=x+self.innovation(t.cat([x,x-previous],-1))
        logits=self.density(code)
        prior=raw_prior(stream)
        logit=logits[...,0]+prior.clamp_min(1.e-12).log()[:,None]
        p=logit.masked_fill(prior[:,None]==0,-t.inf).softmax(-1)
        shape=.95*logits[...,1:].tanh()
        rank=self.rank(t.cat([h,(p[...,None]*code).sum(2)],-1))
        return p,shape,rank
def objective(net,rows):
    obs,event,sensor,stream,labels,rank,effect,truth=rows
    p,mu,r=net(obs,event,sensor,stream)
    nll=terms(p,mu,labels).mean()
    ce=F.cross_entropy(r.flatten(0,1),rank.flatten().long())
    loss=nll+.5*ce
    if net.mode!="likelihood":
        y=(p.unsqueeze(2)@effect.flatten(3)).reshape(len(p),12,5,9)
        residual=y-truth
        def match(x):return F.smooth_l1_loss(x,t.zeros_like(x),beta=.10)
        loss=loss+1.2*match(residual)
        if net.mode!="effect":
            # Common historical commands, actual model-dependent states; response already anchored at a=0.
            loss=loss+1.5*match(residual[::2]-residual[1::2])
            def utility(x):return x[...,0]+1.5*x[...,1:].relu().amax(-1)
            cost=utility(truth)
            act=(-utility(y)/.15).softmax(-1)
            loss=loss+.1*((cost-cost.amin(-1,keepdim=True))*act).sum(-1).mean()
    return loss,nll,ce
def path(mode,s):return ROOT/f"{mode}_{s}.pt"
def ready(mode,s,device="cuda"):
    row=t.load(path(mode,s),map_location=device,weights_only=True)
    check(row["sig"]==source() and row["step"]==STEPS and row["mode"]==mode and row["seed"]==s,"model")
    net=Law(mode).to(device)
    net.load_state_dict(row["model"])
    return net.eval()
@t.no_grad()
def test(net,rows):
    p,mu,rank=net(*rows[:4]);check(bool(t.isfinite(terms(p,mu,rows[4])).all()),"finite law")
    t.testing.assert_close(p.sum(2),t.ones_like(p[:,:,0]),atol=2.e-6,rtol=1.e-6)
    check(not bool((p[rows[3]>.5,:,24:36]>0.).any()),"atom")
    for k in (0,4,10):
        changed=[x.clone()for x in rows]
        changed[0][:,36+2*k:]=.3
        for z in changed[1:3]:z[:,k+1:]=1.2
        for z in changed[4:]:z.fill_(float("nan"))
        for a,h in zip(net(*changed[:4]),(p,mu,rank)):
            t.testing.assert_close(a[:,:k+1],h[:,:k+1],atol=2.e-5,rtol=1.e-5)
    sample=draw(p[:,5],mu[:,5],128)
    check(float(sample.abs().max())<=1.00001 and not bool(((abs(sample[...,1])<.21999)&(sample[...,1]!=0)).any()),"support")
def train(seed,modes):
    verify();base.old.setup(seed,.18)
    stamp=source()
    t0=time.monotonic()
    pack=dataset("pair")
    print("samples",len(pack[0]),t.cuda.max_memory_allocated()//2**20,round(time.monotonic()-t0,1),flush=True)
    for mode in modes:
        base.old.setup(seed,.18)
        dest=path(mode,seed)
        if dest.exists():
            ready(mode,seed);continue
        start=0;curve=[];recent=[];t0=time.monotonic()
        net=Law(mode).cuda()
        opt=t.optim.AdamW(net.parameters(),lr=.00045,fused=True,weight_decay=.02)
        rng=t.Generator(device="cuda").manual_seed(seed+1281)
        partial=dest.with_suffix(".resume")
        if partial.exists():
            state=t.load(partial,map_location="cuda",weights_only=True)
            check(state["sig"]==stamp and state["mode"]==mode and state["seed"]==seed,"resume")
            net.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
            start=state["step"];curve=state["curve"];rng.set_state(state["rng"].cpu())
        for j in range(start,STEPS):
            alpha=.00045*min(1.,(j+1)/256)*(.05+.475*(1.+math.cos(math.pi*j/STEPS)))
            opt.param_groups[0]["lr"]=alpha
            ix=t.randint(len(pack[0])//2,(BATCH,),device="cuda",generator=rng)
            seq=(ix[:,None]*2+t.arange(2,device="cuda")).flatten()
            terms_=objective(net,base.take(pack,seq))
            opt.zero_grad(set_to_none=True);terms_[0].backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            recent.append(t.stack([*[u.detach()for u in terms_],grad]))
            if (j+1)%256==0:
                check(source()==stamp,"changed")
                v=t.stack(recent);recent=[]
                check(bool(t.isfinite(v).all()),"nonfinite")
                curve.append([j+1,*v.mean(0).tolist()])
                print(seed,mode,curve[-1],round(time.monotonic()-t0,1),t.cuda.max_memory_allocated()//2**20,flush=True)
                state=dict(sig=stamp,seed=seed,mode=mode,step=j+1,curve=curve,model=net.state_dict())
                if j+1==STEPS:
                    test(net.eval(),base.take(pack,slice(0,24)))
                    base.old.persist(dest,state)
                    ready(mode,seed)
                    if partial.exists():partial.unlink()
                else:base.old.persist(partial,dict(**state,optimizer=opt.state_dict(),rng=rng.get_state()))
        print('complete',seed,mode,flush=True)
def exercise():
    verify();base.old.setup(4101,.16)
    pack=dataset("pair",smoke=True)
    rows=base.take(pack,slice(0,40))
    print([r.shape for r in rows],flush=True)
    for mode in MODES:
        base.old.setup(4101,.16);net=Law(mode).cuda()
        opt=t.optim.AdamW(net.parameters(),lr=.0004)
        for _ in range(4):
            loss,nll,ce=objective(net,rows)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            check(bool(t.isfinite(norm)) and bool(net.density[-1].weight.grad.abs().sum()>0),"gradient")
            opt.step()
        test(net.eval(),rows)
        print(mode,sum(x.numel()for x in net.parameters()),float(loss.detach()),t.cuda.max_memory_allocated()//2**20,flush=True)
    # Known within-cell density: the first moment is 1/2 + eta/6.
    for a in (-.95,.85,0.):
        prob=t.eye(60,device="cuda")
        y=draw(prob,t.full((60,60,2),a,device="cuda"),4096)
        np.testing.assert_allclose(y[:,:,0].mean(1).cpu(),basis.GRID[:,0]+a/36.,atol=2.e-5)
        np.testing.assert_allclose(y[:,:,1].mean(1).cpu(),basis.GRID[:,1]+(.39*a/6.)*(basis.GRID[:,1]!=0.),atol=.0004)
    print("law tests passed",flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":exercise()
    else:train(int(sys.argv[1]),sys.argv[2:] or MODES)
