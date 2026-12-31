"""Learn the discrepancy at finite reference adjustments accepted by the simulation model, not just at an unconstrained tangent.
A candidate is evaluated against its own predicted HOLD, never against another candidate's ground truth."""
from mx_wkdesign import (slot,items,GRIDS,N,S,DIR,verify,np,Task,dep,result,export,Path,os,sys,json)
from kv_learn import torch,nn,tensors,stats,standard,optimize,setup
from zt_model import block,put
from zs_basis import matrix
KINDS=("joint","physics","nofield","individual","norank","direct")
SEEDS=(65101,65102,65103)
F=S+("wk_value.py","mx_wkdesign.py","zt_model.py","kv_learn.py",DIR/"wkdesign/summary/done.json")
KEYS=("sensitivity","field","transform","initial","state","scale")
def records(k,teacher=True,n=None):
    bags=[];labels=[]
    for a,j in items():
        if a!=k or (n is not None and j>=n):continue
        p=verify(DIR/"wkdesign"/slot(k,j))
        bags.append(dict(np.load(p/"inputs.npz")))
        if teacher:labels.append(dict(np.load(p/"truth.npz")))
    join=lambda v:{x:np.concatenate([q[x]for q in v])for x in v[0]}
    return join(bags),join(labels)if teacher else None
def pins(k):return tuple(DIR/"wkdesign"/slot(v,j)/"done.json"for v,j in items()if v==k)
def scales(d,y):
    s={}
    for k in ("state","scale","initial"):s[k+"0"],s[k+"1"]=stats(d[k])
    t=np.sqrt((y["d"]**2).mean((0,1,2,3)))
    s["unit"]=np.maximum(t,1.e-5)
    return s
def design(d,s):
    return tuple(standard(d[k],s[k+"0"],s[k+"1"])if k+"0"in s else d[k]for k in KEYS)
def targets(d,y):
    penalty=y["d"]>1.e-7
    # Posterior units are actions within an observed history. A seed or repeated reading is not another parent.
    status=y["status"]
    valid=status[...,2].all(-1,keepdims=True)
    anyhigh=status[...,3].any(-1,keepdims=True)
    q=np.concatenate((status.mean(-2),valid,anyhigh),-1)
    return d["command"],d["weight"],y["d"],penalty.mean(-2),q
def direction(v):return nn.functional.normalize(v,dim=-1,eps=1.e-9)
class Finite(nn.Module):
    def __init__(self,mode,s):
        super().__init__();self.mode=mode
        put(self,"unit",s["unit"])
        self.obs=block(48,64,32)
        self.row=nn.Parameter(torch.randn(30,12)*.16)
        self.move=block(48,48,16)
        self.read=block(12+32+4+21+6+16+3,80,48)
        self.channel=nn.Linear(48,2)
        self.fuse=block(48*3+8,80,7)
    def forward(self,G,Q,M,I,X,S,z):
        # Arbitrary leading history axes, then candidate index, 48 active coefficients.
        n=z.shape[:-2];flat=lambda a:a.reshape(-1,*a.shape[len(n):])
        G,Q,M,I,X,S,z=map(flat,(G,Q,M,I,X,S,z))
        b,c=z.shape[:2];prior=self.mode=="physics"
        if prior:G=torch.cat((G[:,:4],G[:,:3]),1)
        u=direction(z)
        slope=(G@z.transpose(-1,-2)[:,None]).permute(0,3,2,1)
        normal=(direction(G)@u.transpose(-1,-2)[:,None]).permute(0,3,2,1)
        radius=z.square().sum(-1,keepdim=True).clamp_min(1.e-16).sqrt()
        typical=(torch.linalg.vector_norm(G,dim=-1).transpose(1,2)[:,None]*radius[...,None]/np.sqrt(48.))
        difference=slope/self.unit[:,None]
        levels=torch.cat((difference.asinh(),normal,(typical/self.unit[:,None]).log1p()),-1)
        # Project every jointly predicted disturbance using EXACTLY the same normalized action.
        a=direction((M@z.transpose(-1,-2)).transpose(-1,-2))
        field=(Q@a.transpose(-1,-2)[:,None]).permute(0,3,2,1)
        center=field.mean(-1)
        info=torch.stack((center,field.std(-1,unbiased=False),field.amax(-1),field.amin(-1),
             (12.*field).sigmoid().mean(-1),field.relu().mean(-1)),-1)
        state=self.obs(torch.cat((X,S),-1))
        change=self.move(u)
        m=z.reshape(b,c,8,6)
        dose=torch.stack((torch.log1p(1.e3*radius[...,0]),torch.log1p(1.e3*z.abs().amax(-1)),
             torch.log1p(1.e6*m[:,:,:4].square().mean((-2,-1)))),-1)
        if prior:state=state*0.
        if self.mode in ("physics","nofield","direct"):info=info*0.
        if self.mode=="direct":levels=levels*0.
        factors=(self.row[None,None].expand(b,c,-1,-1),state[:,None,None].expand(-1,c,30,-1),
          I.transpose(1,2)[:,None].expand(-1,c,-1,-1),levels,info,
          change[:,:,None].expand(-1,-1,30,-1),dose[:,:,None].expand(-1,-1,30,-1))
        h=self.read(torch.cat(factors,-1))
        v,logits=self.channel(h).unbind(-1)
        if self.mode!="direct":v=v+difference.mean(-1).clamp(-10.,10.)
        prob=logits.sigmoid()
        score=torch.stack((v[...,0],v[...,1],v[...,2:6].amax(-1),v[...,6:].amax(-1),
            prob[...,6:].mean(-1),prob[...,6:].amax(-1),v[...,6:].relu().mean(-1),prob[...,2:6].mean(-1)),-1)
        p=self.fuse(torch.cat((h[...,:6,:].mean(-2),h[...,6:,:].mean(-2),h[...,6:,:].amax(-2),score),-1))
        return tuple(t.reshape(*n,c,-1)for t in (v,logits,p))
    def utility(self,out):
        v,l,s=out;q=s.sigmoid();t=l.sigmoid()
        pressure=(-v[...,1]*self.unit[1]*1.e3).tanh()
        if self.mode=="individual":
            return .18*pressure-.25*t[...,:6].mean(-1)-.55*t[...,6:].amax(-1)-.4*t[...,6:].mean(-1)
        return (.60*q[...,5]+.40*q[...,2]+.20*q[...,1]-.65*q[...,6]
                -.08*t[...,6:].mean(-1)+.025*pressure)
    def loss(self,*values):
        z,w,d,penalty,status=values[-5:]
        out=self(*values[:-5],z)
        v,l,s=out
        norm=lambda t:(t*w).sum()/w.sum().clamp_min(1.)
        bce=nn.functional.binary_cross_entropy_with_logits
        a=((v[...,None,:]-d/self.unit).square()+.04).sqrt()
        error=.24*(a.mean((-1,-2))+.40*a[...,:2].mean((-1,-2)))
        sign=bce(l,penalty,reduction="none").mean(-1)
        risk=bce(s,status,reduction="none")
        loss=norm(error+sign)
        if self.mode!="individual":loss+=norm(.65*risk.mean(-1)+.60*risk[...,5]+.24*risk[...,6])
        if self.mode not in ("individual","norank"):
            # Pairwise contrasts are always within one history and the same underlying disturbance.
            real=.60*status[...,5]+.40*status[...,2]+.20*status[...,1]-.65*status[...,6]
            score=self.utility(out)
            delta=real[...,None]-real.unsqueeze(-2)
            mask=delta.abs()*w[...,None]*w.unsqueeze(-2)
            cost=nn.functional.softplus(-6.*delta.sign()*(score[...,None]-score.unsqueeze(-2)))
            loss+=.30*(mask*cost).sum()/mask.sum().clamp_min(1.)
        return loss
