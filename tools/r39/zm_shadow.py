"""Shadow observer: subtract predicted report deltas, preserve common closed-loop motion."""
from zk_solve import (prep,sw_sample,load_control,weigh,plant,ensemble,episode,wrap,sim,support,direction,screen,spline,derive,
                      SOLVE,joint_contact)
from mx_zldata import reconstruct
from zk_io import init_world,controller,report
from mx_core import clip_command
from mx_zltrial import tag
from mx_flow import DIR,verify
import numpy as np
SHADOW=SOLVE+("mx_zldata.py","mx_zltrial.py","zm_shadow.py")
def run(s,m,w,r,i,seq,pred,sub=2,rep=0):
    a=controller(s,m,w,geometry=False)
    env=init_world(s,r,i,sub,rep);assert seq.shape==(39,6) and pred.shape==(39,12)
    log=[];sig=[];cmd=[];flags=[];obs=[];c=[]
    try:
        for k in range(64):
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            sensor=y-pred[k-25]if k>=25 else y
            u,f,h,flag=a.step(k,sensor);c.append(u.copy())
            if k>=25:
                u,b=clip_command(u+seq[k-25],cmd[-1],a.ref["q"])
                flag=b or flag
            cmd.append(u);sig.append(h);flags.append(flag);log.append(env.advance(k,u))
    finally:env.reset_parameters()
    scores,_=report(a,log,sig,flags,cmd)
    return dict(cmd=np.stack(cmd),shadow=np.stack(c),sensors=np.stack(obs),y=scores)
def freeze(w):
    # The action Jacobian around the nominal internal command; the virtual feedback branch is held fixed.
    y=sim(w,log=True)
    p,mat,c,*rest=w["args"]
    c0=c.copy();c0[:2]=0.
    u=y["h"][::50,6:12].copy()
    v=dict(w,plan=np.column_stack((u,np.zeros_like(u))),args=(p,mat,c0,*rest))
    q=sim(v,log=True);gap=abs(q["y"]-y["y"]).max()
    assert gap<1.e-8,gap
    return v,y["h"],float(gap)
def pair(W,base,move):
    x=sim(W,move,log=True)["h"]
    d=(x-base)[::50]
    u=d[:,6:12].copy();v=np.column_stack((d[:,24:30],d[:,12:18]))
    assert abs(v[0]).max()<=1.e-10
    return u,v
def open_action(v,a,d):
    b=derive(v,spline());p=support(a,d)
    z=direction([b],p,a.geom,a.ref["qr"][25:],width=5.,axis=.45)
    return screen([b],z,p)[0]
