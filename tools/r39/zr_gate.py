"""Price high-level measurement innovations using only the first 19 packets.
All differences are paired within parent. Probe benefit must exceed reading without the probe."""
import numpy as np
from mx_zrlate import GROUP,batches,RULES,LF
from mx_flow import DIR,verify
from dx_contactctl import joint_contact
ARMS=("natural","pulse","tracking","info","guard")
SIGNALS=("net","net_slide","extra","extra_slide","gain_mae","joint","high")
def files(parts):
    return tuple(DIR/"zrlate"/(p+k)/"done.json"for part in parts for k in batches(part)for p in ("pre",""))
GF=LF+("zr_gate.py","dx_contactctl.py")
def read(part,truth=True):
    rows=[]
    for k in batches(part):
        with np.load(verify(DIR/"zrlate"/("pre"+k))/"sealed.npz")as f:
            d={x:f[x]for x in ("mu","h","aux","choice")}
        if truth:d.update(dict(np.load(verify(DIR/"zrlate"/k)/"truth.npz")))
        rows.append(d)
    a={k:np.concatenate([d[k]for d in rows])for k in rows[0]}
    assert a["h"].shape==(GROUP[part][1],19,197)
    return a
def features(h,z):
    # k=18 is the final packet entering the gate. No target labels, time of change or later actions.
    assert h.shape[1:]==(19,197)
    local=h[:,:,:72].reshape(len(h),19,6,12)
    env=h[:,:,72:85];force=env[:,:,5]-env[:,:,6]
    signal=np.concatenate((local[:,:,:,[0,2,3,4,5,7,8,9]].reshape(len(h),19,-1),env,force[:,:,None]),-1)
    y=np.column_stack([z,signal[:,0],signal[:,10:15].mean(1),signal[:,15:].mean(1),signal[:,-1],
                signal[:,-1]-signal[:,15],signal[:,8:].std(1)])
    return y.astype(float)
def contrasts(d,rule):
    q=RULES.index(rule);v=d["y"][:,:,:,:,q,:];b=d["y"][:,0,:,0,0,:]
    baseline=b[:,None,:,None]
    z=joint_contact(v,baseline)
    outcome=v.mean(2)
    net=outcome[:,0,1]-outcome[:,1,1]
    priced=outcome[:,0,0]-outcome[:,1,0]
    revenue=outcome[:,:,0]-outcome[:,:,1]
    extra=revenue[:,1]-revenue[:,0]
    assert abs(extra+priced-net).max()<1.e-9
    mae=abs(d["mu"][:,:,:, -1]-d["gain"][:,None,None])
    joint=z["joint"].all(2).astype(float);high=z["over5"].any(2).astype(float)
    return np.column_stack((net[:,0],net[:,1],extra[:,0],extra[:,1],mae[:,0,1]-mae[:,1,1],
           joint[:,1,1]-joint[:,0,1],high[:,0,1]-high[:,1,1]))
def fit(f,t,rule):
    x=features(f["h"],f["aux"]);y=contrasts(f,rule)
    s=x.mean(0);a=x.std(0).clip(1.e-6)
    rep=lambda x:((x-s)/a).clip(-4.,4.)
    X=rep(x);V=rep(features(t["h"],t["aux"]));truth=contrasts(t,rule)
    mu=y.mean(0);unit=y.std(0).clip(1.e-8)
    scores=[];params=[]
    for linear in (True,False):
        K=kernel(X,X,linear);K2=kernel(V,X,linear)
        for reg in (.1,1.,10.,100.):
            coef=np.linalg.solve(K+np.eye(len(y))*reg,y-mu)
            err=(mu+K2@coef-truth)/unit
            scores.append(float(np.minimum(err**2,16.).mean()))
            params.append(dict(center=s,scale=a,X=X,mean=mu,coef=coef,linear=linear,reg=reg))
    return params[int(np.argmin(scores))],scores
def kernel(x,y,linear):
    a=x@y.T/x.shape[1]
    if linear:return a
    r=(x*x).mean(1)[:,None]+(y*y).mean(1)[None,:]-2.*a
    return np.exp(-np.maximum(0.,r)/2.)+.15*a
def decide(f,h,aux):
    x=features(h,aux)
    u=((x-f["center"])/f["scale"]).clip(-4.,4.)
    Q=kernel(u,f["X"],bool(f["linear"]))@f["coef"]+f["mean"]
    tracking=(Q[:,:2]>0.).all(-1)
    info=tracking&(Q[:,2:5]>0.).all(-1)
    guard=info&(Q[:,5:]>=0.).all(-1)
    return np.stack((np.zeros_like(guard),np.ones_like(guard),tracking,info,guard),1),Q
