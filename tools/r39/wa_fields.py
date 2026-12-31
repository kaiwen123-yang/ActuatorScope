"""Legal physical features and training-only distribution targets for the 48 unlocked coefficients.
The same sensor history and pose transformation are used for all competing directions."""
import numpy as np
from mx_flow import DIR,verify
from mx_wameasure import GROUP,BLOCKS,token,DATA
from zt_input import TF,inputs_for,timed_trace,EPS,IDX,PEAK,basis
from zw_data import features,WF
from kv_learn import stats,standard
from zk_solve import core
SOURCES=TF+WF+DATA+("wa_fields.py",)
def length(x):return np.linalg.norm(x,axis=-1)
def unit(x,eps=1.e-12):return x/np.maximum(length(x)[...,None],eps)
def safe(x):return x/np.sqrt((x*x).sum(-1,keepdims=True)+4.e-12)
def shifted(v,w):
    """Per-interval additive contributions to 16 RMS numerators and candidate extrema of 14 maxima."""
    # Order is force, two in-plane coordinates, six currents and six shaft torques.
    z=v[...,15:30];d=w[...,15:30,:]
    gram=z[...,None]*d
    def pack(a,h):
        xy=a[...,1:3,:].sum(-2,keepdims=True);f=a[...,:1,:]
        return np.concatenate((f,f*h,xy,xy*h,a[...,3:,:]),-2)
    slide=(np.arange(39)<21)[...,None,None].astype(float)
    r=pack(gram,slide)
    amp=np.sqrt(pack(z[...,None]**2,slide)[...,0])
    peak=v[...,30:43];J=w[...,30:43,:]
    tail=(np.arange(39)>=33)[...,None]
    pk=np.concatenate((peak[...,:1],peak[...,:1]*tail,peak[...,1:]),-1)
    M=np.concatenate((J[...,:1,:],J[...,:1,:]*tail[...,None],J[...,1:,:]),-2)
    return r,amp,pk,M
RMS=np.r_[0:4,6:18];PK=np.r_[4,5,18:30]
def cells(x,L):
    z=x["integrated"];W=x["W"];assert W.shape[-3:]==(39,49,60)
    r,a,p,g=shifted(z,W)
    pieces=[];clues=[]
    anchor=x["base"][...,0,:]
    for band in np.array_split(np.arange(5,39),8):
        local=np.zeros((*L.shape[:2],30,60))
        amp=np.zeros((*L.shape[:2],30))
        local[...,RMS,:]=r[...,band,:,:].sum(-3)
        amp[...,RMS]=np.sqrt((a[...,band,:]**2).mean(-2))
        amp[...,PK]=p[...,band,:].max(-2)
        ids=p[...,band,:].argmax(-2)
        local[...,PK,:]=np.take_along_axis(g[...,band,:,:],ids[...,None,:,None],-3).squeeze(-3)
        u=local@L
        value=length(u)
        angle=(unit(u)*unit(x["response"][...,0,:,:]@L)).sum(-1)
        delta=(amp-anchor)/np.maximum(abs(anchor),.001)
        # The magnitudes and slack of losing peaks can be as important as those of the winner.
        hints=np.stack((np.log1p(value*1.e6),angle,np.arcsinh(50.*delta),
                        np.arcsinh(1.e4*(amp-anchor)),np.log1p(abs(amp)*1.e3)),-1)
        pieces.append(unit(u,1.e-11));clues.append(hints)
    return np.stack(pieces,3),np.stack(clues,3)
def encode(x,adapt=True):
    f=features(x,adapt)
    L=f["L"][...,12:]
    assert not f["L"][...,:12].any()and not L[...,:12,:].any()
    Z,H=cells(x,L)
    field=x["response"]@L[:,:,None]
    return dict(h=f["h"],p=f["p"],orbit=f["orbit"],row=f["row"],basis=Z,
        level=H,anchor=safe(field),L=L)
def scales(d):
    q={}
    for k in ("h","p","orbit","row","level"):
        q[k+"0"],q[k+"1"]=stats(d[k])
    return q
def design(d,s):
    args=[standard(d[k],s[k+"0"],s[k+"1"])for k in ("h","p","orbit","row","level")]
    return (*args,d["basis"],d["anchor"])
def goals(Y,L):
    assert Y.shape[-2:]==(30,60)
    return safe(Y@L[:,:,None])
def probes(a):
    # These probes use the prior alone. No subject id, held-back future, learned solution or teacher.
    out=[]
    normals=np.random.default_rng(62502).normal(size=(12,48))
    for m in a.reshape(-1,4,30,48):
        v=m.reshape(-1,48);v=unit(v[length(v)>.1])
        obj=unit(m.mean(0)[:2]).mean(0)
        A=np.eye(48)+12.*v.T@v
        Q=np.linalg.solve(A,normals.T).T
        pre=core(v,np.zeros(len(v)),obj,.7)
        b=unit(pre if pre.any()else -np.linalg.solve(A,obj))
        pp=np.vstack((b,unit(b[None]+.45*unit(Q[:5])),unit(Q[5:10]),unit(normals[:5])))
        out.append(pp)
    return np.stack(out).reshape(*a.shape[:2],16,48)
def parts(k,extra=True):
    f=list(inputs_for(k))
    if extra:f.extend(DIR/"wameasure"/token(k,j,a)/"done.json"for j in range(GROUP[k][1])for a in range(BLOCKS[k]))
    return tuple(f)
def earlier(k,num=None):
    x,t=timed_trace(k,num)
    d=encode(x)
    return {n:v.astype("f")if n!="L"else v for n,v in d.items()},t
def actual(k,j,a,W=False):
    path=verify(DIR/"wameasure"/token(k,j,a))
    with np.load(path/"response.npz")as t:
        y=t["y"][...,IDX]
        res=(y[...,1:61,:]-y[...,61:,:]).swapaxes(-1,-2)/(2.*EPS)
        return (res,t["W"],t["hold"])if W else res
def measured(k,num=None):
    n=GROUP[k][1]if num is None else num
    return np.stack([np.concatenate([actual(k,j,a)for a in range(BLOCKS[k])],axis=1)for j in range(n)])
