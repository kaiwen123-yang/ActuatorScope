"""Causal implementation for the direct-command differential, separate from evaluation."""
from zk_io import controller,init_world,probe,report
from dx_phase import clip_command
import numpy as np
class Shadow:
    def __init__(self,s,m,w,tap,plan,feedback,repair,mode="full"):
        self.live=controller(s,m,w,geometry=False)
        self.base=controller(s,m,w,geometry=False)
        self.nominal=s[0]["d"]["m0"];self.sign=s[3];self.tap=tap
        self.v=plan;self.H=feedback;self.M=repair;self.mode=mode
        self.residual=np.zeros(234);self.error=0.;self.frozen=0.;self.bounds=0.
        assert mode in ("full","blind","half","static")
        self.size=abs(plan).max()
        assert self.size<=.00080001 and not plan[:5].any() and not feedback[:6].any()
        assert repair.shape==(39,12,234)
        assert not any(repair[i,:,6*i:].any()for i in range(39))
    def step(self,k,y):
        a=self.live;b=self.base
        if k==0:
            for p in (a,b):p.start_step(y,self.nominal,self.sign)
        if k==19:probe(a,self.tap);probe(b,self.tap)
        j=k-25
        obs=y
        if j>=6 and self.mode!="blind":
            d=self.H[j]
            if self.mode!="static":d=d+self.M[j,:,:6*j]@self.residual[:6*j]
            obs=y-d*(.5 if self.mode=="half"else 1.)
        u,_,f,hit=a.step(k,y)
        hold,_,_,clip=b.step(k,obs)
        if k<=29:self.frozen=max(self.frozen,float(abs(u-hold).max()))
        if j>=0:
            actual=u-hold
            self.residual[j*6:j*6+6]=actual-self.v[j]
            self.bounds=max(self.bounds,float(abs(actual).max()))
        if 29<=k<63:
            u1=b.ctrl.pi.committed+self.v[j+1]
            target,sat=clip_command(u1,u,a.ref["q"])
            a.ctrl.pi.committed=target
            # Count the shadow's own limit as well as the direct limit.
            hit=clip or sat
        return u,hold,f,hit
def evaluate(s,m,w,r,i,tap,den,rep,z,H,M,mode="full",record=False):
    actor=Shadow(s,m,w,tap,z,H,M,mode)
    env=init_world(s,r,i,den,rep)
    log=[];wire=[];shadow=[];signals=[];hits=[];senses=[]
    try:
        for k in range(64):
            y=env.sensed(k);u,b,q,hit=actor.step(k,y)
            wire.append(u);signals.append(q);hits.append(hit);shadow.append(b)
            if record:senses.append(y)
            log.append(env.advance(k,u))
    finally:env.reset_parameters()
    assert actor.frozen==0. and actor.bounds<=actor.size+1.e-10,(actor.frozen,actor.bounds,actor.size)
    y,v=report(actor.live,log,signals,hits,wire)
    d=dict(y=y,cmd=np.stack(wire),base=np.stack(shadow),frozen=actor.frozen,bounds=actor.bounds,defect=float(abs(actor.residual).max()))
    if record:d.update(packets=np.stack(senses),v=v)
    return d
def privileged(s,m,w,r,i,den,rep,nom,z):
    """Evaluation-only upper comparison on an unavailable real held wire."""
    env=init_world(s,r,i,den,rep)
    a=controller(s,m,w,geometry=False)
    u=[];flags=[];logs=[];signals=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            d=nom[k].copy();sat=False
            if k>=30:d,sat=clip_command(d+z[k-25],u[-1],a.ref["q"])
            a.ctrl.pi.committed=d.copy()
            wire,_,f,_=a.step(k,y);u.append(wire);flags.append(sat);signals.append(f)
            logs.append(env.advance(k,wire))
    finally:env.reset_parameters()
    score,v=report(a,logs,signals,flags[1:]+[False],u)
    return score,np.stack(u)
