"""Public prior grid; hidden settings are for training supervision and physical validation only."""
from pathlib import Path
import os,hashlib,sys,json,ctypes as ct,fcntl,subprocess as sp
import numpy as np,torch
from functools import lru_cache
from mx_flow import DIR,SRC,verify,Task,dep,result
from wb_envelope import FLAGS,K,NOISE,params,call,cuda
from wc_locked import PRE,integrate
from mx_wcstream import nodes,code
from qx_stats import export
TRAIN=(4230011,4096)
CAL=(4230012,384)
DIAG=(4230013,512)
FOLDS=dict(fit=TRAIN,cal=CAL,dev=DIAG)
GRID=np.array([(j,d,v,.12,.006)for j in (.95,1.,1.05)for d in (.95,1.,1.05)for v in (0.,.5,1.)])
NOMINAL=(12,14)
assert np.array_equal(GRID[list(NOMINAL),:3],[[1,1,0],[1,1,1]])
F=tuple(("wb_axis.cu","wb_envelope.py","wb_value.py","wc_locked.py","wc_axis.cu","mx_wcstream.py",
    "wc_stream.py","wc_execute.py","mx_wcsum.py","qx_stats.py","we_bank.py","we_axis.cu","wa_pool.py",
    DIR/"wcverify/summary/done.json",DIR/"wcfour/summary/done.json"))+tuple(
    DIR/"wcfour"/code(r,j)/"done.json"for r,j in nodes())
@lru_cache(None)
def menus():
    ids=set(range(28));active=set()
    for r,j in nodes():
        p=verify(DIR/"wcfour"/code(r,j))
        with np.load(p/"fixed.npz")as t:
            v=t["choice"]
            ids.update(v.ravel().tolist());active.update(v[v[:,1]!=v[:,0],1].tolist())
    assert len(ids)==878 and len(active)==91 and active<=ids
    return np.array(sorted(ids)),np.array(sorted(active))
@lru_cache(None)
def lib():
    src=SRC/"we_axis.cu"
    key=hashlib.sha256(src.read_bytes()+str(FLAGS).encode()).hexdigest()[:20]
    directory=DIR.parent/"kernel";directory.mkdir(exist_ok=True)
    path=directory/("we"+key+".so")
    with (directory/"we.lock").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".build"+str(os.getpid()))
            sp.run(["/usr/local/cuda/bin/nvcc",*FLAGS,str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    h=ct.CDLL(str(path))
    h.ensemble.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
    return h
def bank(data,pre,worlds,steps):
    n=len(data)
    if pre.ndim==2:pre=np.broadcast_to(pre,(n,*pre.shape)).copy()
    if worlds.ndim==2:worlds=np.broadcast_to(worlds,(n,*worlds.shape)).copy()
    p=pre.shape[1];m=worlds.shape[1];d=(n,p,m)
    assert data.shape==(n,5)and pre.shape==(n,p,5)and worlds.shape==(n,m,5)
    assert 0<n*p*m*49<2**28 and 0<steps<=320
    new=lambda *shape:torch.empty(shape,device="cuda",dtype=torch.float64)
    a,b=new(*d,8),new(*d,7,8)
    sig,state,y=new(*d,8),new(*d,8),new(*d,49,4)
    call(lib().ensemble,n,p,m,steps,cuda(data),cuda(pre),cuda(worlds),cuda(K),a,b,sig,state,y)
    assert torch.isfinite(sig).all()and torch.isfinite(state).all()and torch.isfinite(y).all()
    return sig,state,y
def draw(k,start,num,p=8):
    seed,n=FOLDS[k]
    gen=np.random.default_rng([seed,start,62901]);data=params(seed,n)[start:start+num]
    roots,info=menus()
    pre=gen.choice(roots,(num,p))
    pre[:,:2]=gen.choice(info,(num,2))
    pre[:,2]=gen.integers(0,28,num)
    # Nominal actuator data are visible. The other variables are never given to the predictor.
    j,d=gen.uniform(.95,1.05,(2,num,4))
    v=gen.uniform(0.,1.,(num,4));v[:,:2]=np.arange(2)
    fixed=lambda t:np.full_like(v,t)
    beta=fixed(.12);tau=fixed(.006)
    if k=="dev":
        # Untuned out-of-model cases use two transition widths and a distinct lag.
        beta[:,2:]=(.09,.15);tau[:,2:]=(.0055,.0065)
    w=np.stack([j,d,v,beta,tau],-1)
    z=gen.normal(size=(num,p,1,8))*np.tile(NOISE,4)
    return data,PRE[pre],w,z
