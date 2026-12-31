"""Read only signed samples. Parent is never split into new statistical units."""
import numpy as np
from mx_zsdata import EPS,N,batches,GROUP,FILES,DIR,verify,changes
from zs_basis import IDX,PEAK,person,basis,matrix
from mx_flow import Task,dep,result
READ=FILES+("mx_zsdata.py","zs_read.py")
PEAK_ID=np.r_[30:43]
def subset(k,num=None):
    if num is None:num=GROUP[k][1]
    assert num%N==0
    return batches(k)[:num//N]
def files(k,num=None):
    return tuple(DIR/"zsdata"/(p+t)/"done.json"for t in subset(k,num)for p in ("p",""))
def dataset(k,num=None,time_gradient=False):
    X=[];labels=[]
    for t in subset(k,num):
        with np.load(verify(DIR/"zsdata"/("p"+t))/"legal.npz")as v:
            np.testing.assert_array_equal(v["grid"],changes())
            X.append({a:v[a]for a in v.files if a!="grid"})
        with np.load(verify(DIR/"zsdata"/t)/"teacher.npz")as v:
            labels.append({a:v[a]for a in v.files if time_gradient or a!="derivative"})
    stack=lambda lst:{a:np.concatenate([v[a]for v in lst])for a in lst[0]}
    x=stack(X);t=stack(labels);y=t["y"][...,IDX]
    assert t["parent"].tolist()==[person(k,j)for j in range(len(y))]
    v=(y[...,1:61,:]-y[...,61:,:])/(2.*EPS)
    bend=(y[...,1:61,:]+y[...,61:,:]-2.*y[...,:1,:])/(2.*EPS)
    t.update(G=v.swapaxes(-1,-2),level=y[...,0,:],curvature=bend.swapaxes(-1,-2))
    return x,t
def clocks(orbit,peak,margin=1.e-8):
    u=orbit[...,PEAK_ID]
    return np.where(peak>u.max(-2)+margin,-1,u.argmax(-2))
def alignment(A,B):
    len0=np.linalg.norm(A,axis=-1);len1=np.linalg.norm(B,axis=-1)
    cos=(A*B).sum(-1)/np.maximum(1.e-22,len0*len1)
    return cos,len0>1.e-8,len1>1.e-8
