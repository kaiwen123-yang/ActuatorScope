"""Legal inputs and targets. Normalization is fitted only on training units.
Each unit has two mechanisms and a common set of proposed actions. No labels enter construct()."""
from pathlib import Path
import numpy as np
from mx_flow import DIR,verify
from mx_tdteach import FIT,CAL,chunk
KEYS=("hist","X","K","joint_M","joint_J","joint_G","joint_z","past","DG")
READ=np.r_[0:6,16:40]
def construct(v):
    # 39 intervals. Meter channels at k must exclude u_k.
    h=v["hist"]
    a=h[:,:,53:66];r=h[:,:,53]-h[:,:,1];u=h[:,:,2:4]
    norm=np.column_stack(((r*r).sum(1),(r[:,20:]**2).sum(1),(u*u).sum((1,2)),(u[:,20:]**2).sum((1,2)),
                          (h[:,:,35:41]**2).sum(1),(a[:,:,7:]**2).sum(1)))
    K=v["K"].copy()
    K[:,:,30:43]=v["joint_J"]
    K[:,:,49:]=v["joint_M"]
    return dict(hist=h,base=v["X"],learn=v["joint_z"],past=v["past"],prefix=norm,
                kernel=K,gradient=v["joint_G"],physical=v["DG"].mean(1))
def teacher(v):
    # The time mean, RMS and peak labels belong to each interval, not to the future measurement input.
    path=np.concatenate((v["path"],v["reading"]),-1).astype(float)
    y=v["y"][...,READ]
    state=v["state"][:,:,:,:25]
    assert np.array_equal(state,np.broadcast_to(state[:,:1,:1],state.shape))
    finite=path-path[:,:,:1]
    cost=y-y[:,:,:1]
    danger=np.stack((cost>1.e-7,cost>.05*y[:,:,:1]+1.e-7),-1)
    return dict(current=state[:,0,0],level=path[:,:,0].mean(1),effect=finite.mean(1),
                fee=cost.mean(1),risk=danger.mean(1),amount=y[:,:,0].mean(1),
                wire=v["alpha"])
def load(j):
    p=verify(DIR/"tdteach"/chunk(j))
    with np.load(p/"training.npz")as f:
        x=construct({k:f[k] for k in KEYS})
        y=teacher(f)
    return {k:a.astype("f")for k,a in dict(x,**y).items()}
def dataset(idx):
    a=[load(j)for j in idx]
    return {k:np.stack([x[k]for x in a])for k in a[0]}
def stats(d):
    info={}
    def center(k,x):
        v=x.reshape(-1,x.shape[-1]).astype(float)
        info[k+"0"]=v.mean(0)
        info[k+"1"]=np.maximum(v.std(0),1.e-7)
    def magnitude(k,x,minimum=1.e-7):
        v=x.reshape(-1,x.shape[-1]).astype(float)
        info[k]=np.maximum(np.sqrt((v*v).mean(0)),minimum)
    center("h",d["hist"])
    center("b",d["base"])
    magnitude("r",d["learn"]-d["base"])
    magnitude("s",d["current"]-d["hist"][...,53:66])
    magnitude("l",d["level"]-d["learn"])
    magnitude("e",d["effect"][:,:,1:])
    magnitude("p",d["fee"][:,:,1:])
    magnitude("m",d["amount"])
    # Never divide by an empirically constant release/peak label.
    info["p"][5]=max(info["p"][5],1.e-4)
    info["p"][4]=max(info["p"][4],1.e-4)
    return {k:np.asarray(a,"f")for k,a in info.items()}
