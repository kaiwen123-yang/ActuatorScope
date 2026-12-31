"""Joint differentiable training of a packet-conditioned motor world and a constrained trajectory.
The block mapped by C is exactly the block that goes to the nonlinear rollout checks."""
from mx_wyfit import (torch,np,inputs as B_inputs,WireMap,KINDS,encode,supervision,timed_trace,read,target,
        DIR,verify,SEEDS as BASE_SEEDS,name as base_name,sources as files,F as BASE)
from zt_model import block,put,nn
from wj_project import project as qp
from wa_fields import measured,parts
from zu_core import mapping
from zs_basis import basis,matrix
from mx_core import Geometry
from kv_learn import tensors
KINDS=("joint","detached","surrogate","nocross","recurrent","equal","direct")
KIND={k:(k if k in ("recurrent","nocross","direct")else "joint")for k in KINDS}
SEEDS=(64951,64952,64953)
S=tuple(dict.fromkeys(BASE+("wj_learn.py","wj_project.py","dx_activeqp.cpp","mx_wjadjoint.py","wa_fields.py",
         "zu_core.py","mx_core.py",DIR/"wjadjoint/check/done.json",DIR/"wyfit/summary/done.json")))
def start(k,seed):
    base=KIND[k];slot=BASE_SEEDS[SEEDS.index(seed)]
    return DIR/"wyfit"/base_name(base,slot)
def transforms(x):
    result=[]
    for q,s,j in zip(x["q"].reshape(-1,39,6),x["scale"].reshape(-1,6),x["response"].reshape(-1,4,30,60)):
        geom=Geometry(q[0])
        ls=[mapping(geom,dict(q=q,scale=s),j[0],kind=t,duration=5,width=1.55)[0][:,12:]
             for t in ("state","no_pose","equal")]
        result.append(np.stack(ls))
    a=np.stack(result).reshape(*x["q"].shape[:2],3,60,48)
    assert not a[...,:12,:].any()and np.isfinite(a).all()
    return a
def batch(x,K,s):
    u=B_inputs(encode(x),s,K)
    return (*u,x["response"],transforms(x))
def shared(n=432):
    d,t=timed_trace("fit",n)
    a=encode(d);keys=("q","scale","response")
    q={k:d[k]for k in keys};Y=supervision(t)
    truth=np.concatenate((t["G"][:,:,:1],measured("fit",n)),2)
    L=transforms(q);K=read("fit",n)
    return a,K,q["response"],L,Y,truth
def training(data,s):
    a,K,response,L,Y,truth=data
    return (*B_inputs(a,s,K),response,L,*target(Y),truth)
def unit(x,eps=1.e-8):return nn.functional.normalize(x,dim=-1,eps=eps)
def length(x):return torch.linalg.vector_norm(x,dim=-1)
class Joint(nn.Module):
    def __init__(self,k,s):
        super().__init__();self.mode=k;self.B=WireMap(KIND[k],s)
        self.history=block(67,80,64)
        self.orbit=nn.GRU(104+49,64,batch_first=True)
        self.wish=block(64,64,7)
        self.row=nn.Parameter(torch.randn(30,12)*.1)
        self.weigh=block(12+5+4+3+64,72,2)
        put(self,"mix",basis()[:,2:].T/basis()[:,2:].sum(0)[:,None])
        put(self,"identity",np.eye(30)[np.r_[4,18:30]])
    def plan(self,g,sig,prob,p,r,delta,A,L):
        b=len(r)
        # Differentiate the task/null redistribution in the current pose's coordinate systems.
        z=self.orbit(torch.cat((r,delta.clamp(-8.,8.)),-1),self.history(p)[None].contiguous())[0]
        knots=self.mix@z
        u=self.wish(knots)
        posture=torch.exp(.6*u[...,6].tanh()).repeat_interleave(6,-1)
        mult=torch.cat((torch.ones_like(posture[:,:12]),posture),1)
        R=L[:,2]if self.mode=="equal"else L[:,1]+mult[...,None]*(L[:,0]-L[:,1])
        # P contains four physical/estimated fields and the conditioned B field.
        P=torch.cat((A,g[:,None]),1)@R[:,None]
        value=length(P)
        U=unit(P,1.e-10)
        prior,model=U[:,:4],U[:,4]
        consistency=(prior*model[:,None]).sum(-1)
        peak=(prob[:,:,0]@self.identity)
        features=torch.cat((self.row[None].expand(b,-1,-1),torch.log1p(value.transpose(1,2)*1.e5),
             consistency.transpose(1,2),sig[:,:,None].log(),peak[:,:,None],
             (model*model[:,1:2]).sum(-1,keepdim=True),knots.mean(1)[:,None].expand(-1,30,-1)),-1)
        a,h=self.weigh(features).unbind(-1)
        legal=((value[:,4]>1.e-9)&(peak<.91))
        active=(value[:,:4]>1.e-9)
        risk=(1.+.55*torch.sigmoid(h)+.35*sig/(1.+sig)).clamp(1.,2.)
        physical=prior*active[...,None]
        live=model*(legal/risk)[...,None]
        cone=torch.cat((physical.flatten(1,2),live),1)
        # Task objective plus learned effort priorities, plus a state- and time-dependent direct preference.
        priority=unit(torch.sigmoid(a)*legal)
        relief=(priority[...,None]*model).sum(1)
        target=.78*unit(u[...,:6].flatten(1),.08)-.4*(.18*model[:,0]+.82*model[:,1])-.28*relief
        v,e=qp(cone,target)
        return v,e,cone,target,R
    def forward(self,h,p,r,x,W,past,K,square,A,L):
        out=self.B(h,p,r,x,W,past,K,square)
        z,T,G,sig,prob=out
        new=(z-x)/self.B.center
        points=(G,sig,prob,p,r,new,A,L)
        if self.mode=="detached":points=tuple(v.detach()for v in points)
        ans=self.plan(*(v.flatten(0,1)for v in points))
        return out,ans
    def loss(self,*args):
        state,info=self(*args[:10])
        level,truth,actual,noise,pk,y=args[10:]
        z,T,G,sig,prob=state
        # Continue supervising physical trajectories and separate action effects when coupling C to B.
        e=(G-actual)/self.B.g0[:,None]
        hub=lambda x:torch.sqrt(.04+x.square())-.2
        forecast=.33*hub((z-level)/self.B.center).mean()+.52*hub(e).mean()
        forecast+=.47*hub((T-truth)/self.B.w1[:,None]).mean()+.18*hub(e[:,:,:4]).mean()
        forecast+=.075*(-pk*prob.clamp_min(1.e-9).log()).sum(-1).mean()
        mse=(e.detach().square()+(noise/self.B.g0[:,None]).square()).mean(-1)
        forecast+=.06*(sig.log()+.5*mse/sig.square()).mean()
        if self.mode!="nocross":
            d=((G[:,1]-G[:,0])-(actual[:,1]-actual[:,0]))/self.B.inc[:,None]
            forecast+=.24*hub(d).mean()
        step,status,A,d,R=info
        raw=d if self.mode=="surrogate"else step
        actual_direction=unit((R@raw[...,None]).squeeze(-1)[:,12:],1.e-8)
        target=y.flatten(0,1)[...,12:]
        # The scoring direction is normalized in the original coefficient basis, independent of learned pose scaling.
        active=length(target)>1.e-8
        dz=(unit(target)*actual_direction[:,None,None]).sum(-1)
        err=(dz+.045).masked_fill(~active,-2.)
        worst=torch.logsumexp(36.*err.flatten(1),1)/36.
        soft=nn.functional.softplus(28.*err).sum((1,2))/(28.*active.sum((1,2)).clamp_min(1.))
        control=(1.6*worst+4.*soft+.38*dz[...,:2].mean((1,2))).mean()
        # On paired histories check the signed action effect of the *same* decision under both mechanisms.
        if self.mode!="nocross":
            targetv=unit(target).reshape(len(y),2,3,30,48).mean(2)
            estimate=unit(G[...,12:])
            if self.mode=="detached":estimate=estimate.detach()
            diff=estimate[:,1]-estimate[:,0]-(targetv[:,1]-targetv[:,0])
            cross=(diff@actual_direction.reshape(len(y),2,48).transpose(1,2)).square().mean()
            control+=.30*cross
        return forecast+1.35*control,torch.stack((forecast.detach(),control.detach(),(status[:,4]!=0).float().mean(),
              status[:,6].amax(),status[:,5].amax(),status[:,7].amax()))
