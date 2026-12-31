"""Exact finite-menu comparison with two hypothetical load laws and no access to their realized identity."""
from pathlib import Path
import hashlib,os,fcntl,itertools,subprocess as sp
import ctypes as ct,numpy as np,torch
from functools import lru_cache
from mx_flow import DIR,SRC,Task,verify,result,dep
from mx_axis import ACTIONS,collect
from mx_exact import expected
from scipy.special import ndtr
from qx_stats import export
FLAGS=("-O3","-std=c++17","-arch=sm_120","--fmad=false","-Xcompiler","-fPIC","--shared")
FILES=("mx_axis.py","mx_exact.py","wb_axis.cu","wb_envelope.py","qx_stats.py","base39.py","wa_pool.py")
RATES=(1.,.9,.8,.65,.5,.35,.15,0.,-.2,-.4,-1.)
PRIOR=(1.,.35,-.40,-1.)
P0=tuple((v,)*4 for v in PRIOR)
P=np.array(P0+tuple(v for v in itertools.combinations_with_replacement(RATES,4)if v not in P0))
K0=tuple((v,)*2 for v in ACTIONS)
K=np.array(K0+tuple(v for v in itertools.product(ACTIONS,repeat=2)if v not in K0))
assert P.shape==(1001,4)and K.shape==(49,2)
NOISE=np.array([.0015,.032])
OBS=((0,1),(3,1),(4,1),(3,4),(4,4))
def params(r,n):
    rng=np.random.default_rng(r)
    return np.column_stack([rng.uniform(a,b,n)for a,b in ((.018,.045),(14,32),(.6,1.3),(.12,.44),(.6,1.4))])
@lru_cache(None)
def library():
    nvcc="/usr/local/cuda/bin/nvcc"
    src=SRC/"wb_axis.cu"
    h=hashlib.sha256(src.read_bytes()+str(FLAGS).encode()).hexdigest()[:20]
    directory=DIR.parent/"kernel";directory.mkdir(exist_ok=True)
    path=directory/("wb"+h+".so")
    with (directory/"wb.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".build"+str(os.getpid()))
            sp.run([nvcc,*FLAGS,str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    lib=ct.CDLL(str(path))
    lib.simulate.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
    lib.integrate_risk.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
    return lib
def cuda(v):return torch.as_tensor(v,dtype=torch.float64,device="cuda").contiguous()
def call(fn,*v):
    for q in v:
        if isinstance(q,torch.Tensor):assert q.is_cuda and q.is_contiguous()and q.dtype in (torch.uint8,torch.float64)
    torch.cuda.synchronize()
    rc=fn(*(q.data_ptr()if isinstance(q,torch.Tensor)else q for q in v))
    if rc:raise ArithmeticError(rc)
def simulate(data,steps,pre=P,tail=K):
    n,p,k=len(data),len(pre),len(tail)
    assert data.shape==(n,5)and pre.shape==(p,4)and tail.shape==(k,2)
    y=torch.empty((n,2,p,k,4),device="cuda",dtype=torch.float64)
    obs=torch.empty((n,2,p,4,2),device="cuda",dtype=torch.float64)
    call(library().simulate,n,p,k,steps,cuda(data),cuda(pre),cuda(tail),y,obs)
    assert torch.isfinite(y).all()and torch.isfinite(obs).all()
    return y,obs
def evalrisk(y,x,valid):
    n,_,p,k,_=y.shape
    assert x.shape==(n,2,p,4,2) and valid.shape==(n,p,k)
    g=((x[:,1]-x[:,0])/cuda(NOISE)).square().sum(-1).cumsum(-1)[...,2:].sqrt().contiguous()
    r=torch.empty((n,p,6),device="cuda",dtype=torch.float64)
    call(library().integrate_risk,n,p,k,y.contiguous(),valid.byte().contiguous(),g,r)
    err=r[...,5].max().item();v=r[...,:5]
    assert err<1.e-9 and not torch.isnan(v).any()
    assert (v[:,:,2]<=v[:,:,1]+1.e-9).all()and(v[:,:,1]<=v[:,:,0]+1.e-9).all()
    assert (v[:,:,4]<=v[:,:,3]+1.e-9).all()and(v[:,:,3]<=v[:,:,0]+1.e-9).all()
    return v,err
def regions(Y,allowed):
    # Work only on chosen preparations. Last axis = tail index.
    A,B=Y[:,0],Y[:,1];n,k=A.shape
    da=A[...,None]-A[:,None,:];db=B[...,None]-B[:,None,:]
    equal=(da==0.)&(db==0.)&(np.arange(k)[:,None]>np.arange(k)[None,:])
    under=allowed[:,None,:]
    lose=under&(((da>=0.)&(db>=0.)&((da>0.)|(db>0.)))|equal)
    with np.errstate(divide="ignore",invalid="ignore"):cut=np.log(abs(da))-np.log(abs(db))
    lo=np.where(under&(da>0)&(db<0),cut,-np.inf).max(-1)
    hi=np.where(under&(da<0)&(db>0),cut,np.inf).min(-1)
    keep=allowed&~lose.any(-1)&(lo<hi)
    return keep,lo,hi
def policy(Y,allowed,X,T,count,noise):
    # Coarse Y and X always define the likelihood and decisions. T supplies an independent scoring model.
    keep,lo,hi=regions(Y,allowed)
    mu=X.mean(1);delta=(X[:,1]-X[:,0])[:,:count]/NOISE/noise
    d=np.sqrt((delta**2).sum((1,2)))
    shift=((T-mu[:,None])[:,:,:count]/NOISE/noise*delta[:,None]).sum((2,3))
    std=np.where(d<=1.e-12,1.,d)[:,None,None]
    mass=ndtr((hi[:,None]-shift[...,None])/std)-ndtr((lo[:,None]-shift[...,None])/std)
    mass=np.where(keep[:,None],mass,0.)
    idx=np.where(allowed,Y.mean(1),np.inf).argmin(-1)
    blind=np.eye(Y.shape[-1])[idx]
    mass=np.where((d<=1.e-12)[:,None,None],blind[:,None],mass)
    assert abs(mass.sum(2)-1.).max()<1.e-9 and not np.any(mass*~allowed[:,None])
    return mass,idx
