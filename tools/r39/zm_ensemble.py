"""Robust local proposals from an estimated posterior, self-generated packets and peak competition."""
import numpy as np
from zk_solve import (direction,derive,spline,PEAK,DRY,flags,RATIOS,sim,wave,screen,support,ensemble,
    make,surface,belief,noise,draw_scenarios,expansion_by_stamp,load_control,weigh,prep,sw_sample,plant,wrap,episode)
from zl_tangent import linearize,cost,models
from zl_path import learned,PATH_FILES,score,choose,grid
from mx_flow import DIR,verify
PFILES=PATH_FILES+("zm_ensemble.py","mx_zltrial.py")
RULES=("base","half","third","mixed","triple","gain","sensors","box","wrist","edge","steep","tail","joint","wide")
def variables(a,d,nets,reader):
    p,s=belief(d,nets);m=surface(a,d);co=expansion_by_stamp(a.ref,25)
    v=p[:6];std=np.clip(s[:6],.01,.09)
    mat=surface(a,d,p)
    def variant(shift,x=p,S=m):return make(a,d,shift,S,x,co)
    nominal=variant(v)
    eta=draw_scenarios(39,seed=490801,count=2)
    weights=np.sign(np.array([1.,-1.,1.,-1.,1.,-1.]))
    adjusted=[nominal,noise(nominal,eta[1]),noise(nominal,eta[2]),variant(v+std),variant(v-std),
              variant(v,None),variant(v,p,mat),variant(v+std*weights),variant(v-std*weights)]
    base,W=linearize(nominal)
    ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
                 diag=np.r_[d["diag"],p[:11],s[:11]])
    lift,nn,heads=learned(nominal,ctx,base,W,reader)
    # The head disagreement enters only when it is observable in the same recovered state.
    b=[base]+[derive(t,spline())for t in adjusted[1:]]
    return b,nn,heads,lift
def generate(a,d,nets,reader):
    past=support(a,d);g=a.geom;qr=a.ref["qr"][25:]
    b,nn,heads,lift=variables(a,d,nets,reader);v=b[0]["v"]
    M=dict(axis=.45,width=5.)
    def plan(group,**kw):
        return direction(group,past,g,qr,**dict(M,**kw))
    z0=plan([b[0],nn])
    sets=[(z0,[0]),(plan([b[0],nn,*heads]),[0]),(plan([*b[:3],nn]),[0,1,2]),
       (plan([b[0],b[3],b[4],nn]),[0,3,4]),(plan([b[0],b[1],b[2],b[5],nn]),[0,1,2,5]),
       (plan([*b[:6],nn]),[0,1,2,3,4,5]),(plan([b[0],nn],axis=.85),[0]),
       (plan([*b[:3],b[6],nn]),[0,1,2,6]),(plan([*b[:3],nn],bias=2.,width=4.),[0,1,2]),
       (plan([*b[:3],nn],window=np.r_[np.ones(21),np.full(18,1.6)]),[0,1,2]),
       (plan([b[0],nn,b[3],b[4],b[7],b[8]],axis=.7),[0,3,4,7,8]),
       (plan([*b[:3],nn],width=8.),[0,1,2])]
    moves=[np.zeros((39,6))];record=[[0.,0.,0.,0.]]
    for ix,(u,subset)in enumerate(sets):
        trial=grid(v,u)
        if trial is None:
            z=u*0.;gain=alpha=left=right=0.
        else:
            p,q=score(lift,b[0],past,trial);a0=np.maximum(p,q)
            initial=(a0[:,:2].max(-1)<-DRY)&(a0[:,2:].max(-1)<=DRY)
            # Screen only the steps which survived the first two models.
            for step in np.flatnonzero(initial):
                for alt in subset[1:]:
                    w=b[alt];val=sim(w["v"],trial[0][step])["y"]
                    delta=flags(val,w["y"],past)
                    a0[step]=np.maximum(a0[step],delta)
                    if a0[step,:2].max()>=-DRY or a0[step,2:].max()>DRY:break
            ok=(a0[:,:2].max(-1)<-DRY)&(a0[:,2:].max(-1)<=DRY)
            best=np.where(ok,-a0[:,1],0.).argmax()
            alpha=RATIOS[best]if ok[best]else 0.
            z=u*alpha;gain=float(-a0[best,1])if alpha else 0.
            left=float(-p[best,1])if alpha else 0.;right=float(-q[best,1])if alpha else 0.
        moves.append(z);record.append([gain,alpha,left,right])
        if ix==0:
            for factor in (.5,1./3.):
                # Never certify an interpolated action solely by its endpoints.
                move=z*factor;val=sim(v,move,log=True)
                test=(move[None],val["y"][None],wave(val["h"],v["args"][4])[None])
                pp,qq=score(lift,b[0],past,test)
                dh=np.maximum(pp,qq)[0]
                if dh[:2].max()<-DRY and dh[2:].max()<=DRY:
                    moves.append(move);record.append([-dh[1],factor*alpha,-pp[0,1],-qq[0,1]])
                else:moves.append(z*0);record.append([0.]*4)
    assert len(moves)==len(RULES)+1
    return np.stack(moves),np.array(record)
def read():
    m=load_control(["fuse"]);ws=weigh()
    return m,ws,ensemble("joint"),models("tangent")
