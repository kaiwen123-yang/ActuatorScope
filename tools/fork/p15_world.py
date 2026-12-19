"""P15. A shared causal history encoder, corrected latent worlds and independent branch rollouts."""
import torch
from torch import nn
from torch.nn import functional as F

# width, temporal blocks, heads, FF width and independent matched GRU width.
SIZES={"100k":(64,2,4,116,72),"450k":(128,3,4,264,148),
       "1440k":(192,4,4,512,238),"4800k":(320,6,8,584,360),
       "14400k":(384,12,8,780,444)}
SEEDS=(5101,5102,5103)
ABLATIONS=("shift","uniform","no_id","no_state","single","frozen","no_sign","na")
BASE=("fork","plain","gru")
SCALE_KEYS=("motor","speed","load","load_speed","current","integral","reference","rate","heat","friction","filter")
PARAM_KEYS=("kp","kd","ki","limit","inertia","bandwidth","gap","filter_gain",
            "rate_limit","acc_limit","asymmetry","thermal","coulomb")
SCALE=(.4,6.,.4,6.,4.,1.,.4,12.,.03,.15,.4)
P_SCALE=(28.,.65,85.,2.835,.006,210.,.001,1.,1.,1.,.3,.05,1.)
P_ID=(0,1,2,3,4,5,6,10,11,12,13,14,15)
F_SCALE=(.4,4.,8.,1.,8.)
BRANCH=("ev","base","signed","info","influence")


def normalize(s,p):
    param=p[...,list(P_ID)]/p.new_tensor(P_SCALE)
    param[...,8:10]=torch.log1p(param[...,8:10])*.1
    state=s[...,:11]/s.new_tensor(SCALE)
    return torch.cat((state,param),-1)


def classes(p):
    return torch.stack((p[...,7]-1,p[...,8],p[...,9]),-1).long()


def onehot(c):
    return torch.cat([(c[...,k,None]==torch.arange(n,device=c.device)).float()
                      for k,n in enumerate((4,3,4))],-1)


def physical_map(A,B,r):
    # Ridge solve in standardized coordinates, on the 120 observed slots only.
    # Each 10 ms block contributes a signed displacement and a noise sensitivity.
    n,w=A.shape[:2]
    x=.1*A.double().reshape(n,w,240,4)
    lhs=x.transpose(-1,-2)@x+torch.eye(4,device=x.device,dtype=x.dtype)
    L=torch.linalg.solve(lhs,x.transpose(-1,-2)).reshape(n,w,4,12,20).transpose(2,3)
    residual=r.double().clamp(-6,6).reshape(n,w,12,20,1)
    alpha=-(L@residual).squeeze(-1)
    gram=L@L.transpose(-1,-2)
    g=.1*(B.double()-B[:,:,:1].double())
    signed=g.flatten(2,3)@alpha.transpose(-1,-2)
    outer=(g.unsqueeze(-1)*g.unsqueeze(-2)).flatten(-2).flatten(2,3)
    info=(outer@gram.flatten(-2).transpose(-1,-2)).clamp_min(0)
    bias=torch.log1p(info/(info.mean(-1,keepdim=True)+1.e-6))
    return signed.reshape(*g.shape[:-1],12).float(),bias.reshape(*g.shape[:-1],12).float(),alpha.float()


def inputs(d):
    rx=d["rx"]
    valid=(rx[...,4]==0)&(rx[...,3]>=0)
    seen=torch.where(valid[...,None],rx,0.)
    seq=torch.stack((rx[...,0]*3,seen[...,1]*4,seen[...,2]/12,seen[...,5]/5,
          seen[...,3]*250,valid.float(),seen[...,6]*2000,seen[...,7]),-1)
    history=seq.reshape(len(rx),24,80)
    mask=valid[:,-120:][:,None,:,None]
    A=torch.where(mask[...,None],d["A"],0.)
    r=torch.where(mask,d["innovation"],0.)
    infl,info,alpha=physical_map(A,d["B"],r)
    counts=mask.reshape(len(rx),1,12,10,1).float().sum(-2)
    def avg(v):
        return v.reshape(len(rx),4,12,10,-1).sum(-2)/counts.clamp_min(1)
    evidence=torch.cat([avg(torch.asinh(r)/4.),avg(torch.log1p(r.abs())/4.),
                         avg(torch.asinh(A.flatten(-2))/6.),torch.asinh(alpha)/4.],-1)
    # Common order for all models. Only explicit ablations may remove information.
    init=normalize(d["state"],d["params"])
    prior=d["weight"]
    token=torch.cat([init,onehot(classes(d["params"])),torch.log1p(d["score"])[...,None],
                     prior[...,None]],-1)
    return dict(history=history,features=evidence,init=init,token=token,prior=prior,active=counts[:,0,:,0]>0,
             ev=d["events"],base=d["base"],influence=infl,info=info,signed=d["signed"])


def supervision(d):
    return dict(state=normalize(d["state_y"],d["params_y"]),category=classes(d["params_y"]),
                y=d["truth"],ref=d["ref"],future=d["future_y"]/d["future_y"].new_tensor(F_SCALE))


class Block(nn.Module):
    def __init__(self,d,heads,ff,gated=False):
        super().__init__()
        self.heads=heads
        self.gated=gated
        self.pre=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,(4 if gated else 3)*d)
        self.out=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))

    def forward(self,h):
        b,t,d=h.shape
        q,k,v,*gate=self.qkv(self.pre(h)).chunk(4 if self.gated else 3,-1)
        def heads(x): return x.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
        a=F.scaled_dot_product_attention(heads(q),heads(k),heads(v)).transpose(1,2).reshape(b,t,d)
        if self.gated:
            a=a*torch.sigmoid(gate[0])
        h=h+self.out(a)
        return h+self.mlp(h)


class WorldFork(nn.Module):
    def __init__(self,size,kind):
        super().__init__()
        d,l,h,f,g=SIZES[size]
        self.size,self.kind=size,kind
        assert kind in BASE+ABLATIONS
        if kind=="na":
            assert size=="1440k"
            f=384
        self.input=nn.Linear(80,d)
        self.position=nn.Parameter(torch.randn(1,24,d)*.025)
        if kind=="gru":
            self.blocks=nn.GRU(d,g,num_layers=l,batch_first=True)
            self.compress=nn.Linear(g,d)
        else:
            self.blocks=nn.Sequential(*(Block(d,h,f,kind=="na") for _ in range(l)))
        self.memory=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,48))
        self.world=nn.Sequential(nn.Linear(37,48),nn.SiLU(),nn.Linear(48,48))
        self.observation=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,48))
        self.belief=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,36))
        self.key=nn.Linear(48,16)
        self.value=nn.Linear(48,24)
        self.initial=nn.Linear(48+24+11,64)
        self.query=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,16))
        self.evolve=nn.Sequential(nn.Linear(16+24+2+32,48),nn.SiLU(),nn.Linear(48,32))
        self.decode=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,8))
        self.register_buffer("time",torch.arange(20,dtype=torch.float32))
        self.register_buffer("within",torch.arange(10,dtype=torch.float32)*.1)
        self.register_buffer("dyn_cols",torch.tensor([0,1,2,4,7],dtype=torch.long))
        self.register_buffer("dyn_factor",torch.tensor([.25,1.,1.,1.,1.]))
        self.register_buffer("limits",torch.tensor([.12,.6,.12,.6,.6,1.,.3,1.,1.,.8,.3]+[.7]*13))
        nn.init.normal_(self.belief[-1].weight,std=.01)
        nn.init.zeros_(self.belief[-1].bias)
        nn.init.normal_(self.decode[-1].weight,std=.01)
        nn.init.zeros_(self.decode[-1].bias)

    def identify(self,x):
        h=self.input(x["history"])+self.position
        h=self.compress(self.blocks(h)[0]) if self.kind=="gru" else self.blocks(h)
        h=self.memory(h)
        m=self.world(x["token"])
        e=self.observation(x["features"])
        valid=x["active"][:,None,:,None]
        bank=m+h.mean(1)[:,None]+(e*valid).sum(2)/valid.sum(2).clamp_min(1)
        out=self.belief(bank).float()
        delta=self.limits*torch.tanh(out[...,:24])
        latent=x["init"]+delta
        logits=out[...,24:35]
        scores=x["prior"].clamp_min(1.e-12).log()+2.5*torch.tanh(out[...,35])
        weight=scores.softmax(-1)
        if self.kind=="single":
            weight=torch.zeros_like(weight)
            weight[:,0]=1.
        if self.kind=="frozen":
            weight=x["prior"]
        # The estimated state, continuous coefficients and mode probabilities
        # feed the actual transition. They are not detached auxiliary predictions.
        probs=torch.cat([q.softmax(-1) for q in logits.split((4,3,4),-1)],-1)
        if self.kind=="no_state":
            state=x["init"]
            probs=x["token"][...,24:35]
        else:
            state=latent
        start,decay=self.initial(torch.cat((bank,state,probs),-1)).float().chunk(2,-1)
        z0=start.tanh()
        decay=.72+.27*torch.sigmoid(decay)
        read=h[:,None,-12:]+e+m[:,:,None]
        return latent,logits,weight,z0,decay,self.key(read),self.value(read)

    def forward(self,x):
        latent,logits,w,z0,decay,key,value=self.identify(x)
        events=x["ev"]
        signed=x["signed"]
        infl=x["influence"]
        if self.kind=="no_sign":
            infl=torch.zeros_like(infl)
            signed=torch.zeros_like(signed)
        t=self.time.expand_as(signed)*.05
        query=self.query(torch.cat((events,t[...,None],signed[...,None]/12.),-1))
        b,m,p,k,_=query.shape
        score=(query.flatten(2,3)@key.transpose(-1,-2)).float().reshape(b,m,p,k,12)*.25
        # Signed displacement is provided to the content control as well.
        # Only the encoder routing prior differs between plain and fork.
        bias=x["info"]
        if self.kind=="shift":
            bias=bias.roll(3,-1)
        if self.kind not in ("plain","gru","na","uniform"):
            score=score+bias
        if self.kind=="uniform":
            score=score*0
        mask=x["active"][:,None,None,None]
        att=score.masked_fill(~mask,-1.e4).softmax(-1)*mask
        h=(att.flatten(2,3)@value).reshape(b,m,p,k,24)
        direction=(att*infl.float()).sum(-1,keepdim=True)
        drive=self.evolve(torch.cat((query,h,torch.asinh(direction)/4.,signed[...,None]/12.,
                      z0[:,:,None,None,:].expand(-1,-1,p,k,-1)),-1)).float().tanh()
        # Exact diagonal recurrence in parallel: z[k]=a*z[k-1]+(1-a)*u[k].
        a=decay[:,:,None,None,:]
        power=a.pow((self.time+1.)[None,None,None,:,None])
        z=power*(z0[:,:,None,None,:]+torch.cumsum((1.-a)*drive/power,dim=3))
        y=self.decode(z).float()
        offset=80.*torch.tanh(y[...,0])
        slope=12.*torch.tanh(y[...,1])
        correction=offset[...,None]+slope[...,None]*self.within
        correction=correction+signed[...,None]*(1.+torch.tanh(y[...,2:3]))
        trajectory=x["base"].float()+correction.flatten(-2)
        state0=events.index_select(-1,self.dyn_cols).float()
        predicted=state0*self.dyn_factor+y[...,3:].tanh()
        return trajectory,predicted,latent,logits,w


def rms(x):
    return (x.square().mean(-1)+1.e-6).sqrt()


def costs(y,w,ref):
    return (rms(y-ref[:,None,None])*w[:,:,None]).sum(1)


def objective(result,target,kind):
    y,dyn,latent,cat,w=result
    gt,ref=target["y"],target["ref"]
    mean=(y*w[:,:,None,None]).sum(1)
    err=mean-gt
    pos=torch.log1p(rms(err)).mean()
    effect=torch.log1p(rms(err[:,1:]-err[:,:1])).mean()
    # Mixture objective and learned responsibility, one mode per mechanism.
    each=rms(y-gt[:,None]).mean(2)
    mixture=-torch.logsumexp(w.clamp_min(1e-9).log()-torch.log1p(each),dim=1).mean()
    dynerr=torch.asinh((dyn-target["future"][:,None])*5.).abs().mean((2,3,4))
    trans=(dynerr*w).sum(1).mean()
    truth=rms(gt-ref[:,None])
    price=costs(y,w,ref)
    residual=price-truth
    gap=torch.asinh(residual-residual.mean(-1,keepdim=True)).abs().mean()
    regret=((truth-truth.amin(1,keepdim=True))*F.softmax(-price/.75,1)).sum(1)
    decision=torch.log1p(regret).mean()
    state=(latent*w[...,None]).sum(1)
    # Same normalized physical variables on each system. Class targets are
    # indexed by the true simulator only in this loss function.
    error=(state-target["state"]).abs()
    ident=2.*error[:,:11].mean()+error[:,11:].mean()
    for k,v in enumerate(cat.split((4,3,4),-1)):
        prob=(v.softmax(-1)*w[...,None]).sum(1)
        ident=ident+.15*F.nll_loss(prob.clamp_min(1.e-9).log(),target["category"][:,k])
    return pos+1.3*effect+.25*mixture+.4*trans+.25*gap+.4*decision+(0. if kind=="no_id" else .7)*ident
