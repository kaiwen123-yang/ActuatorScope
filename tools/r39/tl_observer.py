"""Task-shared causal observer, soft/explicit force balance, and an action-conditioned one-period model."""
import torch
from torch import nn
import numpy as np
from tl_plant import TASKS,LENGTH,STEPS
from mx_flow import DIR,verify
from mx_tlroll import groups,name
VERSIONS=("residual","coupled","exact","direct","projection","nogain","memoryless","undirected")
def unpack(x,p,g):
    # q_t, i_t and the previously issued command are used. Do not let u_t affect estimates at t.
    J=g[...,48:].reshape(*g.shape[:-1],3,6)
    v=p[...,:6]
    vz=(v*J[...,2,:]).sum(-1)
    # The pressure plate and net force are different quantities.
    depth=-x[...,82]
    contact=(depth>0).to(x.dtype)*torch.relu(900.*depth-5.*vz)
    target=torch.where(x[...,2]>.5,contact,p[...,15])
    prior=torch.cat((p[...,:15],target[...,None],x[...,56:62]),-1)
    cmd=x[...,32:44]
    features=torch.cat((x[...,:32],x[...,44:],prior,g),-1)
    return features,prior,cmd
def read(split,count=None):
    chunks=[]
    for r,j in groups(split)[:count]:
        p=verify(DIR/"tlroll"/name(r,j))
        with np.load(p/"data.npz")as f:chunks.append({k:f[k]for k in ("x","physics","prior","y")})
    a={}
    for k in ("x","physics","prior","y"):
        a[k]=torch.from_numpy(np.concatenate([d.pop(k)for d in chunks]))
    return a
def bundle(d,k):
    # [apparatus, task, mechanism, excitation, time, field]
    n=len(d["x"])
    return [d[s][:,k].reshape(n*6,STEPS,-1)for s in ("x","prior","physics","y")]
def scales(d):
    # Statistics see the fit partition only. Compute per-task residual scales, not a test-dependent dynamic range.
    spec=[];floor=torch.tensor([.001]*6+[.001]*6+[.01]*4+[.04]*6)
    for k,n in enumerate(LENGTH):
        parts=(*bundle(d,k),)
        fields={}
        def add(label,v):
            z=v.reshape(-1,v.shape[-1]).double()
            a=z.sum(0);b=(z*z).sum(0)
            if label not in fields:fields[label]=[a,b,len(z)]
            else:
                fields[label][0]+=a;fields[label][1]+=b;fields[label][2]+=len(z)
        for j in range(0,len(parts[0]),512):
            x,p,g,y=[v[j:j+512,:n]for v in parts]
            h,b,c=unpack(x,p,g)
            add("h",h);add("cmd",c);add("res",y-b);add("direct",y)
            measured=x[...,14:26]
            score=torch.cat((y[...,:16],measured),-1)
            add("rate",score[:,1:]-score[:,:-1])
        block={}
        for name0,(a,b,num)in fields.items():
            m=a/num;s=(b/num-m*m).clamp_min(0.).sqrt()
            low=(floor if name0 in ("res","direct")else torch.cat((floor[:16],torch.full((6,),.0001),torch.full((6,),.005)))if name0=="rate"else 1.e-6)
            block[name0+"0"]=m.float()
            block[name0+"1"]=torch.maximum(s.float(),torch.as_tensor(low).float())
        spec.append(block)
    return {k:torch.stack([s[k]for s in spec])for k in spec[0]}
def apply_balance(x,g,z,gain):
    # qddot and angular velocity are readouts. Approximation error in the nominal relation stays testable.
    M=g[...,:36].reshape(*g.shape[:-1],6,6)
    J=g[...,48:].reshape(*g.shape[:-1],3,6)
    v=z[...,:6];tau=z[...,6:12];a=z[...,16:22]
    axis=x[...,5:8];F=z[...,12:15]
    parallel=(axis*F).sum(-1,keepdim=True)*axis
    F=torch.where(x[...,:1]>.5,F,parallel)
    residual=(M*a.unsqueeze(-2)).sum(-1)+g[...,36:42]+g[...,42:48]*v
    joint=(J*axis.unsqueeze(-1)).sum(-2)
    delta=residual-tau-(J*F.unsqueeze(-1)).sum(-2)
    # Minimum-norm correction on the known external loading direction.
    dot=(delta*joint).sum(-1,keepdim=True)
    F=F+axis*gain[...,:1]*dot/((joint*joint).sum(-1,keepdim=True)+1.e-5)
    scale=gain[...,1:]
    balanced=residual-(J*F.unsqueeze(-1)).sum(-2)
    torque=tau+scale*(balanced-tau)
    task=torch.where(x[...,2:3]>.5,z[...,15:16],(F*axis).sum(-1,keepdim=True))
    return torch.cat((v,torque,F,task,a),-1)
def imbalance(g,z):
    M=g[...,:36].reshape(*g.shape[:-1],6,6);J=g[...,48:].reshape(*g.shape[:-1],3,6)
    v=z[...,:6];a=z[...,16:22];tau=z[...,6:12];F=z[...,12:15]
    return (M*a.unsqueeze(-2)).sum(-1)+g[...,36:42]+g[...,42:48]*v-tau-(J*F.unsqueeze(-1)).sum(-2)
class Observer(nn.Module):
    def __init__(self,k,s):
        super().__init__()
        assert k in VERSIONS
        self.mode=k
        for name0,v in s.items():self.register_buffer("n_"+name0,torch.as_tensor(v,dtype=torch.float32))
        self.register_buffer("mask_time",torch.arange(76)[None,:]<torch.as_tensor(LENGTH)[:,None])
        self.net=nn.Sequential(nn.Linear(174,160),nn.SiLU(),nn.Linear(160,128),nn.LayerNorm(128))
        self.memory=nn.GRU(128,160,batch_first=True)
        self.sign=nn.Linear(288,1)
        self.output=nn.Sequential(nn.Linear(288,160),nn.SiLU(),nn.Linear(160,29))
        self.rate=nn.Sequential(nn.Linear(322,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,28))
    def forward(self,x,p,g,k,h0=None):
        h,base,cmd=unpack(x,p,g)
        def standard(v,n):
            return ((v-getattr(self,"n_"+n+"0")[k,None])/getattr(self,"n_"+n+"1")[k,None]).clamp(-12.,12.)
        obs=self.net(standard(h,"h"))
        if self.mode=="memoryless":
            v=self.memory(obs.reshape(-1,1,128))[0].reshape(len(x),x.shape[1],160);hn=None
        else:v,hn=self.memory(obs,h0)
        layer=torch.cat([obs,v],-1);raw=self.output(layer)
        name0="direct" if self.mode=="direct"else "res"
        z=raw[...,:22]*getattr(self,"n_"+name0+"1")[k,None]+getattr(self,"n_"+name0+"0")[k,None]
        if self.mode!="direct":z=z+base
        if self.mode in ("coupled","projection","exact","nogain","memoryless"):
            gain=raw[...,22:].sigmoid()
            if self.mode=="exact":gain=torch.cat([gain[...,:1],torch.ones_like(gain[...,1:])],-1)
            if self.mode=="projection":gain=torch.ones_like(gain)*.5
            z=apply_balance(x,g,z,gain)
        change=self.rate(torch.cat((layer,standard(z-base,"res"),standard(cmd,"cmd")),-1))
        step=change*self.n_rate1[k,None]+self.n_rate0[k,None]
        y=torch.cat((z[...,:16],x[...,14:26]),-1)+step
        return z,y,hn,self.sign(layer).squeeze(-1)
    def loss(self,x,p,g,y,k):
        z,q,_,logit=self(x,p,g,k)
        label=torch.cat((y[...,:16],x[...,14:26]),-1)
        curr=(z-y)/self.n_res1[k,None]
        fut=(q[:,:-1]-label[:,1:])/self.n_rate1[k,None]
        mask=self.mask_time[k]
        def smooth(d,valid):
            weight=valid.to(d.dtype)
            e=(d.square()+.015).sqrt()
            return ((e.mean(-1)+e[...,15]*.32+e[...,12:15].mean(-1)*.18)*weight).sum()/weight.sum().clamp_min(1.)
        state=smooth(curr,mask);prediction=smooth(fut,mask[:,1:])
        costs=[]
        for err,keep in ((curr,mask),(fut,mask[:,1:])):
            m=err.reshape(-1,2,3,*err.shape[-2:])
            shift=(m[:,1]-m[:,0]).flatten(0,1)
            move=m[:,:,1:]-m[:,:,:1]
            contrast=move[:,1]-move[:,0]
            costs.append(smooth(shift,keep[::6].repeat_interleave(3,0))+.5*smooth(move.flatten(0,2),keep[::6].repeat_interleave(4,0))+
                         smooth(contrast.flatten(0,1),keep[::6].repeat_interleave(2,0)))
        cross=costs[0]+.45*costs[1]
        # The two latent gain signs are training labels. Common rows must induce the same forecast.
        logits=logit.reshape(-1,2,3,76)
        sign=(nn.functional.softplus(logits[:,0])+nn.functional.softplus(-logits[:,1]))*.5
        weight=mask[::6,None,:].float()
        guess=(sign*weight).sum()/weight.sum().clamp_min(1.)/3.
        loss=state+.45*prediction+.05*guess
        if self.mode not in ("residual","nogain"):loss=loss+.090*cross
        return loss,torch.stack([loss,state,prediction,cross,guess]).detach()
