"""ABC joint whole-device inference on causal time cuts. The sensor-side calibration is independent of
the future command, all changes in mechanism or action enter training through separate labels."""
from common import *
import b4_local as geom,b3_field as s,b3_basis as school,b2_belief as base,b2_plant as b,b2_fork as f
import torch as t, torch.nn.functional as F
from torch import nn
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import sys,math
ROOT=b.HOME/"complete_law"
ROOT.mkdir(exist_ok=True)
STEPS=7168
BATCH=24
MASK=geom.ACTIVE
GAP=geom.GAP
FEATURES=9
MODES=("joint","matched","density","effect","no_corr","gru")
def src():return [*geom.src(),*s.source(),sha(Path(__file__))]
def family(z,stream):
    y=(abs(z[:,6:15])>0).astype(float)
    valid=(y[:,None]==MASK[None,:,6:15]).all(-1)
    valid&=(np.arange(6)[None]==5)==(stream[:,None]>.5)
    check((valid.sum(1)==1).all(),"mode")
    return valid.argmax(1)
def chunk(job):
    tag,i=job
    d,true,c,sd,_,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i))as y,np.load(geom.name(tag,i))as g,np.load(school.path(tag,i))as h,np.load(s.g.path(tag,i))as r:
        np.testing.assert_array_equal(y["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(g["sig"],geom.sig(tag,i))
        np.testing.assert_array_equal(h["sig"],school.stamp(tag,i))
        np.testing.assert_array_equal(r["sig"],s.g.sig(tag,i))
        cmd=c.copy()
        moves=np.array([0.,-1.,1.,-2.,2.])[y["actions"]]*step.astype("f")[:,None]
        cmd[:,36:]+=moves.repeat(2,1)
        obs=s.history(cmd,y["measured"])
        err=h["fit_error"]
        latest=err[np.arange(len(cmd))[:,None],np.arange(12),35+2*np.arange(12)]
        event=s.descriptors(d.repeat(12,0),sd.repeat(12,0),y['estimate'].reshape(-1,16),
            y["fitted"].reshape(-1,19),r["detail"].reshape(-1,3),latest.reshape(-1,2)).reshape(len(d),12,43)
        inputs=(obs,event,d[:,12],g["local"],g["width"],g["corr"],g["mean"],g["std"],g["evidence"])
        labels=(true,family(true,d[:,12]),g["jac"],g["common"],h["target"])
        return inputs+labels
def dataset(tag,smoke=False):
    n=64 if tag=="pair" else 192
    size=32 if smoke else b.SPLITS["fit" if tag=="pair" else tag][1]
    jobs=[(tag,i)for i in range(0,size,32)]
    packs=[]
    with ThreadPoolExecutor(4)as pool:
        for j,row in enumerate(pool.map(chunk,jobs)):
            if not packs:
                packs=[t.empty((n*len(jobs),*x.shape[1:]),device="cuda",
                   dtype=t.long if k==10 else (t.float16 if k in (3,5,11) else t.float32))for k,x in enumerate(row)]
            for u,x in zip(packs,row):
                check(np.isfinite(x).all(),"data")
                u[j*n:(j+1)*n].copy_(t.from_numpy(np.ascontiguousarray(x)))
    return packs
@lru_cache(8)
def constants(device):
    return (t.as_tensor(MASK,dtype=t.float32,device=device),t.as_tensor(GAP,dtype=t.float32,device=device))
def trunc(a,width):
    # Normal components conditioned on [-1,-gap] union [gap,1], inactive dimensions are atoms at zero.
    _,gap=constants(a.device)
    mu=a.clamp(-1.,1.)
    std=width.clamp(.012,1.8).maximum(.012+(gap-abs(mu)).relu()/2.7)
    sign=mu.new_tensor([-1.,1.,-1.,1.])
    bounds=t.stack([-t.ones_like(gap),-gap,gap,t.ones_like(gap)],1)
    limit=(bounds-mu[...,None])/std[...,None]
    cdf=t.special.ndtr(limit)
    norm=(cdf*sign).sum(-1).clamp_min(1.e-7)
    correction=((-limit.square()*.5).exp()*(-sign)).sum(-1)/(norm*math.sqrt(2*math.pi))
    return mu,std,cdf,norm,(mu+std*correction).clamp(-1.,1.)
def physical(input_):
    obs,event,stream,local,width,corr,mean,std,evidence=input_
    mask,gap=constants(mean.device)
    mu,sd,_,z,_=trunc(mean,std)
    # A local Gaussian evidence correction, factorizing the truncation and gap normalization.
    s0=mean.new_tensor(geom.PREC).rsqrt()
    basal=trunc(t.zeros_like(s0),s0)[3]
    logz=evidence+.0
    correction=(mask*(z.log()-basal.log())).sum(-1)
    logz=logz+correction
    valid=(t.arange(6,device=mean.device)[None]==5)==(stream[:,None]>.5)
    logz=logz.masked_fill(~valid[:,None],-t.inf)
    return logz.log_softmax(-1),mu,sd
def predict(law):
    prior,mu,sd=law
    mask,gap=constants(mu.device)
    avg=trunc(mu,sd)[4]*mask
    return (prior.exp()[...,None]*avg).sum(-2)
def land(logits,mu,width,u):
    # Inverse conditional CDF with density zero on the forbidden gap.
    mask,gap=constants(logits.device)
    a=(logits.exp().cumsum(-1)[:,None,:]<u[:,:,:1]).sum(-1).clamp_max(5)
    ix=t.arange(len(a),device=a.device)[:,None]
    m,s,cdf,norm,_=trunc(mu[ix,a],width[ix,a])
    p=u[:,:,1:]*norm
    x=cdf[...,0]+p
    x=t.where(x>cdf[...,1],x+cdf[...,2]-cdf[...,1],x)
    value=(m+s*t.special.ndtri(x.clamp(1.e-7,1.-1.e-7))).clamp(-1.,1.)
    value=t.where(value>=0,t.maximum(value,gap),t.minimum(value,-gap))
    return value*mask[a],a
def loss_parts(out,z,mode):
    logp,location,width=out
    rows=t.arange(len(z),device=z.device)
    mu,sd,_,norm,_=trunc(location[rows,:,mode],width[rows,:,mode])
    mask=constants(z.device)[0][mode]
    nll=.5*((z[:,None]-mu)/sd).square()+sd.log()+.5*math.log(2.*math.pi)+norm.log()
    likelihood=(nll*mask[:,None]).sum(-1)
    return -logp[rows,:,mode],likelihood
class Joint(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        check(mode in MODES,"mode")
        self.obs=nn.Linear(8,96);self.timestamp=nn.Parameter(.03*t.randn(60,96))
        self.encoder=nn.GRU(96,96,3,batch_first=True)if mode=="gru" else nn.Sequential(*[base.Encoder()for _ in range(3)])
        self.fusion=nn.Sequential(nn.LayerNorm(139),base.stack(139,160,80))
        self.phase=nn.Parameter(.02*t.randn(10,40))
        self.cause=nn.Parameter(.03*t.randn(16,64))
        self.mechanism=base.stack(4,48,64)
        self.observation=nn.Linear(96,40)
        self.question=nn.Linear(64,40)
        self.evidence=base.stack(2,24,40)
        self.query=nn.Linear(80,64)
        self.mix=base.stack(104,96,64)
        self.qkv=nn.Linear(64,192)
        self.coupling=base.stack(2,16,4)
        self.combine=nn.Sequential(nn.LayerNorm(128),base.stack(128,96,64))
        self.regime=nn.Parameter(t.randn(6,64)*.025)
        self.detail=base.stack(5,48,64)
        self.adjust=nn.Sequential(nn.LayerNorm(64),base.stack(64,96,64))
        self.update=nn.Linear(64,2)
        self.discrete=base.stack(64+80+2,128,1)
        for layer in (self.update,self.discrete[-1]):
            nn.init.normal_(layer.weight,0,.015);nn.init.zeros_(layer.bias)
    def forward(self,obs,event,stream,local,width,corr,mean,std,evidence):
        prior,anchor,initial=physical((obs,event,stream,local,width,corr,mean,std,evidence))
        mask,gap=constants(mean.device)
        n,L=event.shape[:2];device=obs.device
        # Each coordinate sees the data-constrained conditional solution and the same measured stream.
        z=event[:,:,15:31]
        tape=self.encoder(self.obs(obs)+self.timestamp)
        if self.mode=="gru":tape=tape[0]
        k=35+t.arange(L,device=device)*2
        x=tape[:,k]
        h=self.fusion(t.cat([x,event],-1))
        ticks=t.stack([k*0+11,k*0+23,k*0+35,(k-2).clamp_min(35),k],1).repeat(1,2)
        summary=tape[:,ticks]
        if self.mode=="matched":summary=x[:,:,None].expand_as(summary)
        if self.mode in ("matched","no_corr"):corr=t.zeros_like(corr)
        sensor=self.observation(summary)[:,:,None]+self.phase+self.evidence(local)
        priorinfo=t.stack([z,width.log().clamp(-9,1),gap.expand_as(z),width],-1)
        query=self.cause+self.mechanism(priorinfo)+self.query(h)[:,:,None]
        weight=((self.question(query)[:,:,:,None]*sensor).sum(-1)/math.sqrt(40.)).softmax(-1)
        read=(weight[...,None]*sensor).sum(-2)
        a=query+self.mix(t.cat([query,read],-1))
        q,key,val=self.qkv(a).view(n,L,16,3,4,16).permute(3,0,1,4,2,5).unbind(0)
        bias=self.coupling(t.stack([corr,corr.abs()],-1)).permute(0,1,4,2,3)
        share=(((q@key.transpose(-1,-2))*.25+bias).softmax(-1)@val).transpose(2,3).reshape(n,L,16,64)
        unit=a+self.combine(t.cat([a,share],-1))
        e=t.stack([anchor,initial.log().clamp(-9.,2.),(anchor-z[:,:,None]).asinh(),mask.expand_as(anchor),
            ((anchor-z[:,:,None])/initial.clamp_min(.01)).asinh()],-1)
        device_code=unit[:,:,None]+self.regime[:,None]+self.detail(e)
        ck=device_code+self.adjust(device_code)
        dmu,dscale=self.update(ck).unbind(-1)
        location=(anchor+initial*2.*(dmu*.5).tanh()).clamp(-1.,1.)
        sigma=initial*(1.8*(dscale/1.8).tanh()).exp()
        axis=(mask[...,None]*ck).sum(3)/mask.sum(1)[:,None]
        ev=t.stack([prior.clamp(-30.,0.)/5.,evidence.clamp(-50.,0.)/10.],-1)
        code=t.cat([axis,h[:,:,None].expand(-1,-1,6,-1),ev],-1)
        logit=prior.clamp_min(-24.)+self.discrete(code)[...,0]
        posterior=logit.masked_fill(~t.isfinite(prior),-t.inf).log_softmax(-1)
        return posterior,location,sigma
def response(x,mean):
    d=mean-x[1][:,:,15:31]
    return x[12]+(d.unsqueeze(2)@x[11].flatten(3)).reshape_as(x[12])
def objective(net,x):
    law=net(*x[:FEATURES])
    cls,den=loss_parts(law,x[9],x[10])
    mean=predict(law)
    sq=(mean-x[9][:,None]).square().mean(-1)
    loss=cls.mean()+.1*den.mean()+sq.mean()
    if net.mode!="density":
        fresh=response(x,mean);truth=x[13]
        def err(a):
            return F.smooth_l1_loss(a,t.zeros_like(a),beta=.08)
        residual=fresh-truth
        loss=loss+1.25*err(residual)
        if net.mode!="effect":
            # Double intervention relative to the same zero correction and shared command prefixes.
            loss=loss+1.75*err(residual[::2]-residual[1::2])
            def score(a):
                return a[...,0]+1.5*a[...,1:].relu().amax(-1)
            cost=score(truth)
            proposal=(-score(fresh)/.15).softmax(-1)
            loss=loss+.15*((cost-cost.amin(-1,keepdim=True))*proposal).sum(-1).mean()
    return loss,cls.mean(),den.mean(),sq.mean()
def path(mode,seed):return ROOT/f"{mode}_{seed}.pt"
def ready(mode,seed,device="cuda"):
    obj=t.load(path(mode,seed),map_location=device,weights_only=True)
    check(obj["sig"]==src() and obj["mode"]==mode and obj["seed"]==seed and obj["step"]==STEPS,"model")
    net=Joint(mode).to(device)
    net.load_state_dict(obj["model"]);return net.eval()
@t.no_grad()
def test(net,x):
    before=net(*x[:FEATURES])
    check(bool(t.isfinite(predict(before)).all()),"prediction")
    for h in (0,3,10):
        alt=[q.clone()for q in x]
        alt[0][:,36+2*h:]=4.
        for j in (1,3,4,5,6,7,8):alt[j][:,h+1:]=.2
        for a in alt[FEATURES:]:a.zero_()
        y=net(*alt[:FEATURES])
        for a,b0 in zip(before,y):t.testing.assert_close(a[:,:h+1],b0[:,:h+1],atol=4.e-5,rtol=1.e-5)
    logp,mu,sig=(v[:,0]for v in before)
    u=t.rand(len(logp),128,17,device="cuda").clamp(1.e-6,1.-1.e-6)
    z,mode=land(logp,mu,sig,u)
    mask,gap=constants(z.device)
    check(bool((abs(z)<=1.0001).all()) and bool((abs(z)>=gap*mask[mode]).all()),"intervals")
    check(not bool((z*(1.-mask[mode])).any()),"zero atoms")
    check(bool(((mode==5)==(x[2][:,None]>.5)).all()),"stream")
def exercise():
    verify();base.old.setup(4101,.12)
    rows=base.take(dataset("pair",True),slice(0,48))
    a,b0,c=physical(rows[:FEATURES])
    print("inputs",[x.shape for x in rows],flush=True)
    print("physical",[float(y.mean()) for y in loss_parts((a,b0,c),rows[9],rows[10])],flush=True)
    # Verify inverse sampling using deterministic integration, including gaps and always-zero coordinates.
    step=(t.arange(2048,device="cuda")+.5)/2048
    points=step[None,:,None].expand(3,2048,17).contiguous()
    for mode in range(6):
        logits=t.full((3,6),-t.inf,device="cuda")
        logits[:,mode]=0.
        means,sds=(x[:3,5] for x in (b0,c))
        z,which=land(logits,means,sds,points)
        exact=predict((logits,means,sds))
        t.testing.assert_close(z.mean(1),exact,rtol=.001,atol=.001)
    for mode in MODES:
        base.old.setup(4101,.12)
        net=Joint(mode).cuda()
        opt=t.optim.AdamW(net.parameters(),lr=.0005)
        for _ in range(4):
            loss,*other=objective(net,rows)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            check(bool(t.isfinite(norm)) and bool(net.update.weight.grad.abs().sum()>0),"grad")
            opt.step()
        test(net.eval(),rows)
        print(mode,sum(x.numel()for x in net.parameters()),float(loss.detach()),float(norm),t.cuda.max_memory_allocated()//2**20,flush=True)
def train(seed,modes):
    verify();base.old.setup(seed,.105)
    all_inputs=dataset("pair")
    print("loaded",seed,len(all_inputs[0]),t.cuda.max_memory_allocated()//2**20,flush=True)
    stamp=src()
    for mode in modes:
        dest=path(mode,seed)
        if dest.exists():ready(mode,seed);continue
        base.old.setup(seed,.105)
        net=Joint(mode).cuda()
        optim=t.optim.AdamW(net.parameters(),lr=.00035,fused=True,weight_decay=.025)
        gen=t.Generator(device="cuda").manual_seed(1125+seed)
        partial=dest.with_suffix(".resume")
        curve=[];recent=[];start=0;t0=time.monotonic()
        if partial.exists():
            obj=t.load(partial,map_location="cuda",weights_only=True)
            check(obj['sig']==stamp and obj["mode"]==mode and obj["seed"]==seed,"resume integrity")
            start=obj["step"];curve=obj["curve"]
            net.load_state_dict(obj["model"]);optim.load_state_dict(obj["optimizer"])
            gen.set_state(obj["rng"].cpu())
        for step in range(start,STEPS):
            optim.param_groups[0]["lr"]=.00035*min(1.,(step+1)/256.)*(.05+.475*(1+math.cos(math.pi*step/STEPS)))
            sel=t.randint(len(all_inputs[0])//2,(BATCH,),device="cuda",generator=gen)
            idx=(2*sel[:,None]+t.arange(2,device="cuda")).flatten()
            terms=objective(net,base.take(all_inputs,idx))
            optim.zero_grad(set_to_none=True);terms[0].backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.)
            optim.step()
            recent.append(t.stack([*[h.detach()for h in terms],norm]))
            if (step+1)%256==0:
                check(src()==stamp,"model version")
                vals=t.stack(recent);recent=[]
                check(bool(t.isfinite(vals).all()),"finite")
                curve.append([step+1,*vals.mean(0).tolist()])
                state=dict(mode=mode,seed=seed,step=step+1,sig=stamp,model=net.state_dict(),curve=curve)
                print(seed,mode,curve[-1],round(time.monotonic()-t0,1),t.cuda.max_memory_allocated()//2**20,flush=True)
                if step+1==STEPS:
                    test(net.eval(),base.take(all_inputs,slice(0,24)))
                    base.old.persist(dest,state);ready(mode,seed)
                    if partial.exists():partial.unlink()
                else:base.old.persist(partial,dict(**state,optimizer=optim.state_dict(),rng=gen.get_state()))
        print('complete',seed,mode,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":exercise()
    else:train(int(sys.argv[1]),sys.argv[2:] or MODES)
