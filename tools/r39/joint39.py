"""A conditions the same B that generates the nominal and conditional control branches."""
from base39 import *
import torch as t
from torch import nn
import torch.nn.functional as F
import memory_observer38 as prev
import servo39
import laws37
from latent_predict38 import tensor

METHODS=("joint","uncond","direct","reset","single","nodiff","never","origin","separate","neural")
MODELS=OUT/"fit"
MODELS.mkdir(exist_ok=True)
LOADS=("imax","irms","smax","srms","grid_imax","grid_irms","grid_smax","grid_srms")
PLOTS=(0,2,4,6)
UNITS=(1.,.035,.015,.035,.015,.035,.015,.035,.015)
SCALE=(.004,.25,.15,.004,.11,.13,.14,.18,.14,.15)
EPS=1.e-7


def ancestor(method):
    assert method in METHODS
    return "neural" if method=="neural" else "nodiff" if method=="never" else "memory"


def files(method,seed):
    f=MODELS/f"{method}_{seed}.pt"
    return [f,f.with_suffix(".resume"),f.with_suffix(".json")]


def conditioned(gram,b):
    # Five simultaneous ridge contrasts, with the coordinate under test unpenalized in its score.
    g=gram.double()
    idx=t.arange(5,device=g.device)
    eye=(idx[:,None]==idx).to(g.dtype)
    inv,info=t.linalg.inv_ex(g+eye,check_errors=False)
    diag=inv.diagonal(dim1=-2,dim2=-1)
    mu=(inv@b.double()[...,None]).squeeze(-1)
    s=1./diag-1.
    d=mu/diag
    rel=s/(g.diagonal(dim1=-2,dim2=-1)+1.)
    values=t.cat((s,10.*mu,2.*d-s,10.*rel),-1)
    # Fail at the loss and receipt checks rather than silently replacing a singular solve.
    return values.masked_fill((info!=0)[...,None],t.nan).to(gram.dtype)


def metrics(y,ref,zero=False):
    # y (..., time, 11), ref (batch, time)
    q,s,i=y[...,4],y[...,5],y[...,6]
    goal=ref.view((len(ref),)+(1,)*(q.ndim-2)+(-1,))
    rms=lambda v:v.square().mean(-1).clamp_min(1.e-18).sqrt()
    grid=lambda v:v.mean(-1).clamp_min(1.e-18).sqrt()
    return t.stack((1.e3*rms(q if zero else q-goal),abs(i).amax(-1),rms(i),abs(s).amax(-1),rms(s),
             y[...,7].amax(-1),grid(y[...,8]),y[...,9].amax(-1),grid(y[...,10])),-1)


def changes(x):
    d=x-x[:,:1]
    return t.cat((-d[...,:1],d[...,1:]),-1)


def contrasts(path):
    return t.stack([abs(path[...,6]),abs(path[...,5]),path[...,7],path[...,9]],-1)


def slack(path):
    # A candidate cannot change its own common command prefix. Return signed active peak slack.
    raw=contrasts(path)
    split=(path[...,0]!=path[:,:1,:,:,0]).to(t.int32).cumsum(-1)>0
    post=t.where(split[...,None],raw,0.).amax(-2)
    cap=raw[:,:1].amax(-2)
    return post-cap,split.any(-1)


class Joint(prev.Observer):
    def __init__(self,method):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__("neural"if method=="neural"else "reset"if method=="reset"else "memory")
        self.variant=method
        self.register_buffer("effect_unit",t.tensor(UNITS))
        self.register_buffer("tau_scale",t.tensor(SCALE))
        ix=t.triu_indices(5,5)
        where=t.zeros((5,5),dtype=t.long)
        where[ix[0],ix[1]]=t.arange(15)
        self.register_buffer("cross",(where+where.T-t.diag(where.diag())).flatten(),persistent=False)
        # Same risk head dimension whether posterior contrasts are supplied or masked.
        self.agenda=nn.Sequential(nn.Linear(256,32),nn.LayerNorm(32),nn.SiLU())
        self.test=nn.Sequential(nn.Linear(93,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,9))
        if method=="neural":
            self.dense=nn.Sequential(nn.Linear(160,80),nn.SiLU(),nn.Linear(80,4))
        else:
            self.gate[0]=nn.Linear(123,128)

    @t.no_grad()
    def evidence(self,old,proposal,prev_u,cmd,y,runner=prev.hist.forward):
        residual,v,end=super().evidence(old,proposal,prev_u,cmd,y,runner)
        g=v.index_select(-1,self.cross).unflatten(-1,(5,5))
        b=v[...,15:20]
        conditional=conditioned(g,b)
        if self.variant in ("direct","uncond"):
            conditional=t.zeros_like(conditional)
        if self.variant=="direct":
            v=t.zeros_like(v)
        return residual,t.cat([v,conditional],-1),end

    def revise(self,z,logp,new,lp,h,previous,command,received,runner=prev.hist.forward,flow=prev.hist.end):
        r,summary,end=self.evidence(z,new,previous,command,received,runner)
        here=t.cat((end,z[...,8:]),-1)
        scale=t.cat((self.units,self.device_units))
        diff=(new-here)/scale
        features=t.cat([self.embed(h)[:,None].expand(-1,6,-1),diff.asinh(),r.asinh(),
                 (.1*summary).asinh(),.2*logp[...,None],.2*lp[...,None]],-1)
        assert features.size(-1)==123
        raw=self.gate(features).float()
        alpha=raw[...,:5].sigmoid()
        beta=raw[...,5:9].sigmoid()
        inherit=(-raw[...,9]).sigmoid()
        mass=(lp+inherit*(logp-lp)+2.*raw[...,10].tanh()).log_softmax(-1)
        shared=(mass.exp()*alpha[...,3]).sum(1,keepdim=True)
        alpha=t.cat((alpha[...,:3],shared[:,:,None].expand(-1,6,1),alpha[...,4:]),-1)
        slow=z[...,8:]+alpha.index_select(2,self.slow_id)*(new[...,8:]-z[...,8:])
        advanced=flow(t.cat((z[...,:8],slow),-1),previous,command)
        fast=advanced+beta.index_select(2,self.fast_id)*(new[...,:8]-advanced)
        return t.cat((fast,slow),-1),mass,alpha,beta,summary

    def posterior(self,feat,u,packets,supervised):
        # Use one pass over the actual history. The final two blocks belong to the second request.
        logits,z,h,drive,observed=self.observe((feat,u),packets,supervised)
        weights=logits.softmax(-1)
        states=t.cat([z,drive[:,:,None].expand(-1,-1,6,-1)],-1)
        return weights,states,h,logits,observed

    def neural_path(self,z,prob,h,last,packet,goal,plans,coeff):
        n,k,H=plans.shape
        hidden=self.neural_init(prob,z,h,packet).repeat_interleave(k,0)
        sensed=packet[:,None].expand(-1,k,-1)
        raw=sensed
        prior=last[:,None].expand(-1,k)
        mem=t.zeros_like(prior)
        values=[]
        identity=t.zeros(n,k,dtype=t.long,device=goal.device)
        row=t.arange(n,device=goal.device)[:,None]
        for j in range(H):
            cmd,mem=laws37.action(sensed,goal[:,j,None],mem,prior,coeff[None],plans[:,:,j])
            hidden,response=self.neural_advance(hidden,cmd.flatten(),raw.reshape(-1,3))
            aux=self.dense(hidden).view(n,k,4)
            combined=t.cat([response.reshape(n,k,6),aux,hidden.view(n,k,-1)],-1)
            same=(identity[:,:,None]==identity[:,None])&(cmd[:,:,None]==cmd[:,None])
            identity=same.to(t.int32).argmax(2)
            once=combined[row,identity]
            prop=once[...,:6]
            aux=once[...,6:10]
            hidden=once[...,10:].reshape(n*k,-1).contiguous()
            raw=prop[...,:3]
            sensed=(raw/self.resolution).round()*self.resolution
            prior=cmd
            pair=t.stack((prop[...,5],prop[...,4]),-1).abs()
            peak=pair+.1*F.softplus(aux[...,:2])
            square=peak.square()*aux[...,2:].sigmoid()
            extra=t.stack((peak,square),-1).flatten(-2)
            values.append(t.cat((cmd[...,None],prop,extra),-1))
        return t.stack(values,2)[:,:,None]

    def roll(self,state,last,packet,goal,offset,coeff):
        prob,z,h=state
        point=(prob[...,None]*z).sum(1,keepdim=True)
        if self.method=="neural":
            path=self.neural_path(z,prob,h,last,packet,goal,offset,coeff)
        else:
            expanded=point if self.variant=="single"else t.cat([point,z],1)
            path=servo39.branch(expanded,last,packet,goal,offset,coeff)
        return path

    def assess(self,state,path,goal,offset):
        prob,z,h=state
        if self.variant=="separate":
            prob,h,path=prob.detach(),h.detach(),path.detach()
        cost=metrics(path,goal)
        effect=changes(cost)
        unit=self.effect_unit
        central=effect[:,:,0]
        margin=central/unit
        after,split=slack(path)
        if path.size(2)==7:
            children=effect[:,:,1:]/unit
            weight=prob[:,None,:,None]
            mean=(children*weight).sum(2)
            sd=(((children-mean[:,:,None]).square()*weight).sum(2)+1.e-8).sqrt()
            mass=((effect[:,:,1:]>EPS)*weight).sum(2)
            alt=(after[:,:,1:]*weight).sum(2)
            moving=(split[:,:,1:]*weight.squeeze(-1)).sum(2,keepdim=True)
        else:
            mean=margin
            sd=t.zeros_like(mean)
            mass=(central>EPS).float()
            alt=after[:,:,0]
            moving=split.float()
        relative=offset-offset[:,:1]
        sent=path[:,:,0,:,0]-path[:,:1,0,:,0]
        generic=t.stack([relative.abs().amax(-1)/.02,relative.abs().mean(-1)/.01,
                 sent.abs().amax(-1)/.02,sent.abs().mean(-1)/.01,
                 1.-(sent!=0.).float().mean(-1),prob.max(-1).values[:,None].expand(-1,len(offset[0])),
                 t.full_like(relative[:,:,0],offset.size(-1)/20.)],-1)
        base=cost[:,:1,0].expand_as(central)
        features=t.cat([margin.asinh(),mean.asinh(),sd.asinh(),mass,(after[:,:,0]/.035).asinh(),
            (alt/.035).asinh(),moving,(.02*base/unit).asinh(),generic,
            self.agenda(h)[:,None].expand(-1,offset.size(1),-1)],-1)
        assert features.size(-1)==93
        logits=self.test(features)
        fixed=(offset==offset[:,:1]).all(-1)
        return central,logits.masked_fill(fixed[...,None],-30.),effect


def start(method,seed,device="cuda"):
    t.manual_seed(seed)
    net=Joint(method)
    init=prev.fetch(ancestor(method),seed,"cpu").state_dict()
    if method!="neural":
        old=init["gate.0.weight"]
        assert old.size(1)==103
        # M input order: 32 history, 31 contrasts, 12 residuals, 26 scores and two log masses.
        init["gate.0.weight"]=t.cat((old[:,:101],old.new_zeros(128,20),old[:,101:]),1)
    r=net.load_state_dict(init,strict=False)
    assert not r.unexpected_keys and all(k.startswith(("effect_unit","tau_scale","agenda.","test.","dense."))for k in r.missing_keys)
    return net.to(device)


def fetch(method,seed,device="cuda"):
    f,_,r=files(method,seed)
    sig=read(r)
    assert sig["model"]==sha(f) and sig["source"]["tools/r39/joint39.py"]==sha(__file__)
    net=Joint(method)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.eval().to(device)
