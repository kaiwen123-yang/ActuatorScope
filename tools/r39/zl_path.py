"""Couple the learned, state-conditioned differential response directly into continuous pose and path search."""
from zk_solve import (sim,derive,spline,support,direction,screen,flags,PEAK,DRY,wrap,
                       episode,prep,load_control,weigh,sw_sample,plant,ensemble,RATIOS)
from mx_zldata import reconstruct
from zl_tangent import linearize,Lift,cost,rows,FILES,models,wave,SEEDS,label
from mx_flow import DIR
import numpy as np
PATH_FILES=FILES+("zl_path.py",*tuple(DIR/"zlfit"/label(k,s)/"done.json"for k in ("tangent","nodual")for s in SEEDS))
def matrix(G):return np.pad(G,((0,0),(0,6)))
def learned(w,p,r,W,nets):
    lift=Lift(p,r["trace"],nets)
    G,indiv=lift.gradients(W)
    def view(grad):
        return dict(r,G=matrix(grad),y=np.r_[cost(lift.base),r["y"][-1]])
    return lift,view(G),[view(g)for g in indiv]
def combine(a,b,f):
    return dict(a,G=a["G"]*(1.-f)+b["G"]*f,y=a["y"]*(1.-f)+b["y"]*f)
def grid(v,ray):
    u=ray[None]*np.array(RATIOS)[:,None,None]
    if abs(u).max()<1.e-10:return None
    q=[sim(v,z,log=True)for z in u]
    tr=np.stack([wave(a["h"],v["args"][4])for a in q])
    return u,np.stack([a["y"]for a in q]),tr
def score(lift,w,past,trials):
    u,y,rows=trials;yp=lift.forecast(rows,u)
    base=cost(lift.base)
    before=np.r_[base,w["y"][-1]]
    pred=np.column_stack((cost(yp),y[:,30]))
    return flags(y,w["y"],past),flags(pred,before,past)
def choose(ray,trial,du,dz,mode):
    # Protect all active rows. Never modify the external acceptance test.
    if mode=="both":dc=np.maximum(du,dz)
    elif mode=="net":dc=dz
    elif mode=="physics":dc=du
    else:dc=du*(1-mode)+dz*mode
    ok=(dc[:,:2].max(1)<-DRY)&(dc[:,2:].max(1)<=DRY)
    if not ok.any():return np.zeros_like(ray),0.,0.
    k=int(np.where(ok,-dc[:,1],-np.inf).argmax())
    return trial[0][k],float(-dc[k,1]),RATIOS[k]
SCHEMES=("hold","base","state_broad","tangent","mix","together","stack","nointeraction",
          "net_broad","guard","rank_only","low")
def plans(a,d,nets,readers,test=False):
    w,p=reconstruct(a,d,nets);past=support(a,d);geo=a.geom;qr=a.ref["qr"][25:]
    raw,G=linearize(w)
    lift,net,each=learned(w,p,raw,G,readers[0])
    alt,nd,_=learned(w,p,raw,G,readers[1])
    dev=None
    if test:
        gap,tan,z=lift.validate(p,w,readers[0])
        rel=lambda m:float(np.linalg.norm((net["G"][:,:234]@z-tan)[m])/max(1.e-10,np.linalg.norm(tan[m])))
        dev=np.r_[gap,rel(slice(None)),rel(slice(0,4)),rel(slice(6,18)),rel(slice(18,30))]
        assert gap<.002 and np.isfinite(dev).all(),dev
    mix=combine(raw,net,.5)
    W=dict(axis=.45,width=5.)
    setups=[([raw],{},"physics"),([raw],W,"physics"),([net],{},"net"),([mix],{},.5),
            ([raw,net],{},"both"),([raw,*each],{},"both"),([nd],{},"net"),([net],W,"net"),
            ([raw,net],W,"both"),([raw],{},"net"),([combine(raw,net,.2)],{},.2)]
    chosen=[np.zeros((39,6))];diag=[[0.,0.,0.,0.]];memo={}
    for key,(bundle,kw,kind)in zip(SCHEMES[1:],setups,strict=True):
        ray=direction(bundle,past,geo,qr,**kw)
        k=ray.tobytes()
        if k not in memo:memo[k]=grid(w,ray)
        tr=memo[k]
        if tr is None:chosen.append(np.zeros_like(ray));diag.append([0.,0.,0.,0.]);continue
        d0,d1=score(alt if key=="nointeraction"else lift,raw,past,tr)
        u,g,alpha=choose(ray,tr,d0,d1,kind)
        chosen.append(u)
        h=RATIOS.index(alpha)if alpha else -1
        diag.append([g,alpha,-d0[h,1]if alpha else 0.,-d1[h,1]if alpha else 0.])
    assert len(diag)==len(SCHEMES)
    return np.stack(chosen),np.array(diag),dev
