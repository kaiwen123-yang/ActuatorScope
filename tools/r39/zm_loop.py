"""Causal actuation of the output corrections with the unmodified digital servo as reference."""
from zk_io import (init_world,controller,probe,report,sw_sample,load_control,weigh,plant,episode,ZFILES)
from mx_core import clip_command
from of_policy import intervene
import numpy as np
LOOP=ZFILES+("zm_loop.py","of_policy.py")
RULES=("same","robust1","all","head","wrist","half","light","local","source","prior","slow","delta","plane","lift","edge","terminal")
def parameters(k):
    # Which feedback coordinates are filtered, time window and clipping scale.
    values=dict(same=(0,0.,0.),robust1=(0,.55,2.),all=(0,.5,2.),
            head=(0,.7,2.),wrist=(0,.7,2.),half=(24,.5,2.),light=(0,.25,1.),
            local=(24,.55,2.),source=(0,.65,1.),prior=(0,.20,.5),slow=(0,.75,5.),
            delta=(0,.6,.3),plane=(0,.7,2.),lift=(0,.45,1.),edge=(0,.55,2.),terminal=(45,.7,1.))
    return values[k]
def feedback(a,k,cache,mode,cmd):
    p=a.ctrl.pi;ref=a.ref
    start,rate,lim=parameters(mode)
    if k==0:
        J=a.geom.terms(ref["start"])[3]
        err=ref["map"][:,:2]@J[:2]
        scale=np.maximum(2.e-6,np.linalg.norm(p.lateral*err,axis=1)*.00010)
        v=np.ones(6)
        if mode in ("robust1","local","head","wrist","delta"):v[1:5]=0.
        if mode=="head":v[5]=0.
        if mode=="wrist":v[0]=0.
        cache.update(scale=scale,v=v,G=np.eye(6)-np.linalg.pinv(J)@J)
    z=p.committed-p.preview[k]
    face=ref["axis"][min(63,k+1)]*p.integral
    if mode in ("plane","source"):z-=face
    if mode=="lift":z=face
    if mode=="edge":
        # The axis direction is allowed to adapt per posture; goals are fixed.
        J=a.geom.terms(ref["qr"][k])[3];cache["G"]=np.eye(6)-np.linalg.pinv(J)@J
    hit=False
    if mode!="same"and start<=k<63:
        dx=cache.get("last",z)-z
        delta=rate*np.clip(dx,-lim*cache["scale"],lim*cache["scale"])*cache["v"]
        if mode in ("source","edge"):delta=cache["G"]@delta
        q,hit=clip_command(p.committed+delta,cmd,ref["q"])
        z+=q-p.committed;p.committed=q
    cache["last"]=z
    return hit
def run(s,m,w,r,i,mode,rep=0,sub=2,mv=None,tap=0):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,sub,rep)
    z=[];sig=[];mask=[];wire=[];cache={}
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            if k==24 and mv is not None:intervene(a,np.vstack((np.zeros((5,6)),mv)),np.zeros(2))
            u,f,h,hit=a.step(k,y);hit=feedback(a,k,cache,mode,u)or hit
            wire.append(u);sig.append(h);mask.append(hit);z.append(env.advance(k,u))
    finally:env.reset_parameters()
    y,x=report(a,z,sig,mask,wire)
    return y,np.stack(wire)
