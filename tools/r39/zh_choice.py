"""Conditioned comparison of interventions. The rank for one option never uses a sibling trajectory."""
from mx_zhdata import GROUPS,batches,N,ACTIONS,HB,DIR,verify
from zq_value import targets
from kv_learn import stats,standard,tensors,torch,nn,setup,optimize,save
import numpy as np
HF=HB+("mx_zhdata.py","zh_choice.py","zf_retract.py")
FIELDS=("h","context","orbit","signals","channel","ref","anchor","amp","outside","ok")
def sources(k):
    return tuple(DIR/"zhdata"/(pre+t)/"done.json"for t in batches(k)for pre in ("","pre"))
def read(k):
    rows=[];lab=[]
    for t in batches(k):
        with np.load(verify(DIR/"zhdata"/("pre"+t))/"legal.npz")as f:rows.append({n:f[n]for n in FIELDS})
        y=np.load(verify(DIR/"zhdata"/t)/"outcomes.npz")["y"]
        labels=targets(y)
        lab.append({n:z.reshape(len(y),2,*z.shape[1:])for n,z in labels.items()})
    collect=lambda v:{key:np.concatenate([t[key]for t in v])for key in v[0]}
    return collect(rows),collect(lab)
def scales(x,y):
    out={}
    for k in ("h","context","orbit"):out[k+"0"],out[k+"1"]=stats(x[k])
    rms=lambda t,d:np.sqrt(np.mean(t*t,axis=d,dtype=float)).clip(1.e-7).astype("f")
    out["signal"]=rms(x["signals"],(0,1,2,3))
    out["channel"]=rms(x["channel"],(0,1,2))
    out["level"]=rms(y["common"]-x["anchor"],(0,1))
    out["change"]=rms(y["change"],(0,1,2))
    return out
def design(x,s):
    scale=lambda v,h:(v/h).clip(-10.,10.).astype("f")
    z=[standard(x[k],s[k+"0"],s[k+"1"])for k in ("h","context","orbit")]
    amp=np.stack((np.log1p(x["amp"]*10.),x["outside"],np.maximum(.02,x["amp"])),axis=-1)
    return (*z,scale(x["signals"],s["signal"]),scale(x["channel"],s["channel"]),
            scale(x["ref"],s["change"]),amp,x["ok"].astype("f"))
def labels(x,y,s):
    return ((y["common"]-x["anchor"])/s["level"],y["change"]/s["change"],y["rise"],y["label"])
def block(n,h,m):return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,m))
def value(p):
    return p[...,2]+.45*p[...,4]+.08*p[...,1]-2.*p[...,3]
class Compare(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key
        self.register_buffer("groups",torch.arange(30))
        self.history=nn.GRU(197,64,batch_first=True);self.prior=block(253,96,64)
        self.base=nn.GRU(98,64,batch_first=True)
        self.anchor=block(64,64,30);self.signal=nn.Linear(110,64,bias=False)
        self.dyn=nn.GRU(64,64,batch_first=True)
        self.mod=nn.Linear(64,64);self.projection=block(450,112,72)
        self.agent=block(64+64+72+3,128,80)
        self.token=nn.Embedding(30,16);self.local=nn.Linear(80,32)
        self.share=block(15+16+32+2,64,2)
        self.choice=block(80+60,112,6)
    def forward(self,h,p,a,d,u,ref,amp,valid):
        n,g,c=d.shape[:3];flat=lambda y:y.flatten(0,1)
        state=self.history(flat(h),self.prior(flat(p))[None].contiguous())[1]
        t=self.base(flat(a),state)[0];lev=self.anchor(t[:,-1])
        r=self.signal(flat(d))*(1.+self.mod(t).tanh()[:,None])
        if self.key=="recurrent":r=self.dyn(r.flatten(0,1))[1][0].reshape(n*g,c,-1)
        else:r=r.mean(2)
        if self.key=="flat":r=r*0.
        hidden=torch.cat((t[:,None,-1].expand(-1,c,-1),r,self.projection(flat(u).flatten(-2)),flat(amp)),-1)
        q=self.agent(hidden)
        local=self.local(q)[:,:,None].expand(-1,-1,30,-1)
        ids=self.token(self.groups)[None,None].expand(n*g,c,-1,-1)
        z=self.share(torch.cat([flat(u),ids,local,lev[:,None,:,None].expand(-1,c,-1,-1),flat(ref)[...,None]],-1))
        delta=flat(ref)+z[...,0]*flat(amp)[...,2:3]
        rise=z[...,1]
        if self.key=="nocost":delta=flat(ref)
        delta=delta*(flat(amp)[...,:1]>.00101).float()
        out=self.choice(torch.cat([q,delta,rise],-1))
        return tuple(y.reshape(n,g,*y.shape[1:])for y in (lev,delta,rise,out[...,:5],out[...,5]))
    def loss(self,h,p,a,d,u,ref,amp,valid,mean,dy,rise,events):
        lev,v,l,z,rank=self(h,p,a,d,u,ref,amp,valid)
        ce=nn.functional.binary_cross_entropy_with_logits
        rob=lambda t:torch.sqrt(.04+t.square())-.2
        nonzero=(amp[...,0]>.00101).float()
        loss=.55*(ce(z,events,reduction="none")*nonzero[...,None]).mean()
        loss+=.62*(ce(l,rise,reduction="none")*nonzero[...,None]).mean()
        if self.key!="nocost":
            err=(v-dy)/(.12+amp[...,2:3])
            loss+=.22*rob(lev-mean).mean()+.3*rob(err).mean()+.16*rob(err[...,:2]).mean()
            if self.key!="nocross":loss+=.23*rob(err[:,1]-err[:,0]).mean()
        expected=value(events)
        dif=lambda t:t[...,None]-t[...,None,:]
        if self.key!="marginal":
            benefit=dif(expected)
            mask=valid[...,None]*valid[...,None,:]
            loss+=1.2*(nn.functional.softplus(-dif(rank)*benefit.sign())*benefit.abs()*mask).mean()
        if self.key!="nocross":
            dev=z.sigmoid()-events
            loss+=.20*rob(dev[:,1]-dev[:,0]).mean()
        return loss
def net_input(x):
    return {k:x[k][None,None]for k in FIELDS}
@torch.no_grad()
def ranks(x,models,device="cpu"):
    data=tensors(design(x,models[0][1]),device);passed=x["ok"]
    outputs=[m(*data)for m,_ in models]
    p=torch.stack([o[3].sigmoid()for o in outputs]).mean(0)
    score=value(p)
    if models[0][0].key!="marginal":
        # Only pairwise differences of the ranking head are identified. Center at the hold for the bounded term.
        r=torch.stack([o[4]for o in outputs]).mean(0)
        score=score+.18*torch.tanh(r-r[...,:1])
    out=score.cpu().numpy()
    assert np.isfinite(out).all()
    def select(z):return np.where(passed.any(-1),np.where(passed,z,-np.inf).argmax(-1),0)
    return dict(rank=select(out),point=select(value(p).cpu().numpy()),score=out,p=p.cpu().numpy())
