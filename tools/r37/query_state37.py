"""At a decision instant, keep both persistence and refit branches of a single actuator model.

A correction acts on physical initial conditions and the constitutive memory before
any action is supplied. The decoder is the trained, frozen R37 electromechanical step.
"""
import sys
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F

from base37 import D,SCALE,UNIT,SEEDS,sha,get,load,save,write,sign
from query_data37 import Q,TRAIN,TEST,FLOW,cad,bank37,first
import motor37 as motor
import learn37 as tr
import feedback37 as fb

NAMES=('full','mass','state','unpaired')
DATA=('s','h','e','lp','j','support','command')
H=10


def read_inputs(tag):
    f=Q/'estimate'/f'{tag}.npz'
    g=get(f.with_suffix('.json'))
    assert g['sha']==sha(f) and g['visible']==sha(Q/'primary'/f.name)
    return load(f)


def encode_path(seed,tag):
    return Q/f'encoded_{seed}'/f'{tag}.npz'


@t.inference_mode()
def prefix(model,b):
    state=fb.history(model,b)
    old=cad.advance('port',model,state,b,True)
    plus=cad.update(model,old,b)
    # The active s,h,e,log-mass,J are sufficient for autonomous continuation.
    # Keep both estimates in the local coordinates of their own physical reference.
    s,h,e,w,j=(t.stack([old[k],plus[k]],1)for k in (1,2,3,4,5))
    logp=w.log_softmax(-1)
    n,r=b['seen'].shape[:2]
    x=b['seen'][...,1:].unflatten(-1,(8,6))
    diff=(b['sensor'][:,:,None,:]-x[...,:3])
    taps=b['coords']
    progress=s.new_full((n,1),r/8.)
    hold=b['held'].log1p()
    # Last eight slots encode only already issued commands and measurements.
    physical=t.cat([x,(diff*12.).asinh()],-1).transpose(1,2)
    residual=F.pad(physical,(0,0,8-r,0)).flatten(-2)
    seq=t.cat([b['seen'][...,:1],b['sensor']],-1)
    record=t.cat([F.pad(seq,(0,0,8-r,0)).flatten(1),progress,hold],-1)
    support=t.cat([residual,b['last'],taps,b['evidence'][:,-1],b['context'][:,None].expand(-1,8,-1)],-1)
    return dict(s=s,h=h,e=e,lp=logp,j=j,support=support,command=record)


def encode(seed,tags):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    model=tr.load_model(tr.key('port',seed))
    w=sha(tr.LOGS/(tr.key('port',seed)+'.pt'))
    for tag in tags:
        a=read_inputs(tag)
        p=encode_path(seed,tag)
        meta=p.with_suffix('.json')
        receipt=sha(Q/'estimate'/p.name)
        if meta.exists():
            old=get(meta)
            assert old['sha']==sha(p) and old['weight']==w and old['bank']==receipt
            continue
        parts=[]
        for j in range(0,len(a['xs']),512):
            b=fb.tensor_bank(a,j,j+512)
            z=prefix(model,b)
            parts.append({k:v.cpu().numpy()for k,v in z.items()})
        out={k:np.concatenate([r[k]for r in parts],0)for k in DATA}
        assert out['support'].shape==(len(a['xs']),8,136) and out['command'].shape==(len(a['xs']),35)
        assert all(np.isfinite(v).all() for v in out.values())
        save(p,**out)
        write(meta,dict(sha=sha(p),weight=w,bank=receipt,source=sign(__file__,cad.__file__,motor.__file__)))
        print('state',seed,tag,flush=True)


class Query(nn.Module):
    """Correct both local mechanical states, sharing the same constitutive decoder."""
    def __init__(self,mode,port):
        super().__init__()
        self.port=port.requires_grad_(False)
        self.mode=mode
        self.incoming=motor.mlp(136+35,224,128)
        # h and s are local to each hypothesis. Use both predictions for comparison;
        # a command or hypothetical response never enters this measurement update.
        d=(motor.FAST+motor.LOCAL+8+2)
        self.assess=motor.mlp(128+2*d,256,128)
        self.device=motor.mlp(8*128,224,96)
        self.infer=nn.Sequential(nn.Linear(128+96+d+1,256),nn.SiLU(),
                    nn.Linear(256,192),nn.SiLU(),nn.Linear(192,1+motor.FAST+motor.LOCAL+6))
        with t.no_grad():
            self.infer[-1].weight.mul_(.01)
            self.infer[-1].bias.zero_()
        self.register_buffer('branches',t.tensor([-1.,1.]).view(1,2,1,1))
        self.register_buffer('scales',t.tensor(SCALE))
        self.register_buffer('units',t.tensor(UNIT,dtype=t.float32))

    def assimilate(self,b):
        s,h,e,lp,j,support,cmd=(b[k]for k in DATA)
        n=len(s)
        if self.mode in ('normal','flush','uniform'):
            if self.mode=='uniform':
                total=lp-t.log(lp.new_full((),2.))
            else:
                take=(cmd[:,32]>=.999) if self.mode=='normal' else cmd[:,32]>=0.
                valid=t.stack([~take,take],1)
                total=t.where(valid[...,None],lp,-t.inf)
            return (None,s,h,e,None,j,None),total.flatten(1).softmax(1).view(n,2,8)
        v=self.incoming(t.cat([support,cmd[:,None].expand(-1,8,-1)],-1)).float()
        phase=t.cat([s,h,e,(lp*.2)[...,None],(j*80.-1.)[...,None]],-1)
        d=self.assess(t.cat([v,phase[:,0],phase[:,1]-phase[:,0]],-1)).float()
        shared=self.device(d.flatten(1)).float()
        inp=t.cat([d[:,None].expand(-1,2,-1,-1),shared[:,None,None].expand(-1,2,8,-1),
                   phase,self.branches.expand(n,2,8,1)],-1)
        values=self.infer(inp).float()
        evidence,slow,fast,change=values.split((1,motor.LOCAL,motor.FAST,6),-1)
        if self.mode!='mass':
            s=s+.7*slow.tanh()
            h=h+.55*fast.tanh()
            dq,dw,df,dl,di,dj=change.tanh().split(1,-1)
            # Retain the latest reading coordinates, modify the load, bristles
            # and effective drive correction of each possible mechanism.
            e=t.cat((e[...,:2],e[...,2:3]+.14*dq,e[...,3:4]+.38*dw,e[...,4:5]+.32*di,
                     (e[...,5:6]+.55*df).clamp(-1.,1.),(e[...,6:7]+.55*dl).clamp(-1.,1.),e[...,7:]),-1)
            j=j*(1.+.5*dj[...,0])
        logits=lp+(0. if self.mode=='state' else 4.5*evidence[...,0].tanh())
        weight=logits.flatten(1).softmax(1).view(n,2,8)
        return (None,s,h,e,None,j,None),weight

    @staticmethod
    def tile(state,k):
        # No new observations during a preview. The frozen interval transition
        # needs s,h,e,J. g and odds are used only in the measurement update.
        return tuple(None if v is None else v[:,None].expand(-1,k,*v.shape[1:]).flatten(0,2)
                     for v in state)

    def open(self,state,b):
        plans=t.stack([b['before'],b['after']],2)
        n,k,_,h,_=plans.shape
        x=self.tile(state,k)
        cmd,r=motor.standardize(plans.flatten(0,2))
        rows=[]
        for j in range(h):
            x,v=self.port.advance_worlds(x,cmd[:,j],r[:,j])
            rows.append(v)
        return t.stack(rows,2).unflatten(0,(n,k,2))

    def controlled(self,state,b,held=None):
        # One closed continuation for every hypothesized source state and each action.
        if held is not None:
            params=held
            n,k,_=params.shape
            h=30
        else:
            n,k=b['first'].shape
            h=10
        repeat=lambda v:v[:,None].expand(-1,k,-1,*v.shape[2:]).flatten(0,2)
        xs,ms=repeat(b['xs']),repeat(b['ms'])
        delays=fb.tiles(b['delay'],k*2)
        packet=fb.tiles(b['packet'],k*2)[:,None].expand(-1,8,-1)
        mem=packet[...,0]*0.
        target=fb.tiles(b['ref'],k*2)
        x=self.tile(state,k)
        rows=[]
        previous=delays[:,1]
        if held is not None:
            coeff=held.flatten(0,1).repeat_interleave(2,0)[:,None]
        for j in range(h):
            if held is not None:
                sent,mem=fb.laws.action(packet,target[:,j:j+1],mem,previous,coeff)
            elif j==0:
                sent=b['first'].reshape(n*k,1).repeat_interleave(2,0).expand(-1,8)
            else:
                ref=target[:,j:j+1]
                u=ref+.15*(ref-packet[:,:,0])-.004*packet[:,:,1]
                sent=t.maximum(previous-.047,t.minimum(previous+.047,u)).clamp(-.15,.15)
            with t.no_grad():
                v,end=bank37.roll(xs,ms,delays,sent[:,None,None])
                xs=end[:,0]
                delays=t.stack([delays[:,1],sent],1)
            x,y=self.port.advance_worlds(x,sent/.08,v[:,0,0]/self.scales)
            packet=(y[...,:3].detach()*self.scales[:3]/self.units).round()*self.units
            rows.append(t.cat((sent[...,None]/.08,y),-1))
            previous=sent
        return t.stack(rows,2).unflatten(0,(n,k,2))

    def forward(self,b):
        state,weight=self.assimilate(b)
        return self.open(state,b),self.controlled(state,b),weight


if __name__=='__main__':
    encode(int(sys.argv[1]),sys.argv[2:])
