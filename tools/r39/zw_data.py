"""Response-space inputs for an unrolled constrained direction. No actuator truth in features()."""
import numpy as np
from mx_core import Geometry
from zs_read import files,READ,dataset,basis
from kv_learn import stats,standard
from zu_core import mapping
WF=READ+("zw_data.py","zu_core.py","mx_core.py")
def features(x,adapt=True,delay=5):
    n,g=x["aux"].shape[:2];B=basis().T;B=B/B.sum(1,keepdims=True)
    poses=x["q"].reshape(-1,39,6)
    scales=x["scale"].reshape(-1,6)
    baseline=x["response"].reshape(-1,4,30,60)
    geo=Geometry(poses[0,0])
    L=[]
    for q,s,m in zip(poses,scales,baseline):
        mode="state"if adapt else "equal"
        L.append(mapping(geo,dict(q=q,scale=s),m[0],kind=mode,duration=delay,width=1.55)[0])
    L=np.stack(L).reshape(n,g,60,60)
    p=x["response"]@L[:,:,None]
    r=np.linalg.norm(p,axis=-1)
    y=p/np.maximum(r[...,None],1.e-9)
    row=np.stack([np.log1p(1.e5*r),r>1.e-9],-1).transpose(0,1,3,2,4).reshape(n,g,30,8)
    orbit=B@np.concatenate((x["ref"],x["corrected"]-x["ref"],x["q"]),-1)
    a=np.concatenate([x["aux"],x["past"],x["base"][:,:,0],x["scale"]],-1)
    return dict(h=x["h"],p=a,orbit=orbit,y=y,row=row,L=L)
def target(y,f):
    v=y["G"]@f["L"][:,:,None]
    norm=np.linalg.norm(v,axis=-1)
    u=v/np.maximum(norm[...,None],1.e-9)
    return u,(norm>1.e-9).astype(float)
def stats_for(f):
    s={}
    for k in ("h","p","orbit","row"):s[k+"0"],s[k+"1"]=stats(f[k])
    return s
def design(f,s):
    std=lambda k:standard(f[k],s[k+"0"],s[k+"1"])
    return std("h"),std("p"),std("orbit"),f["y"],std("row")
def sample(split,j=None,no_pose=False):
    x,y=dataset(split,j)
    f=features(x,not no_pose)
    return f,target(y,f)
