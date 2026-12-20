"""Build normalized, whitened history evidence and causal seven-plan physical forecasts."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from p19_bench import digest, store_json, require, RES
from p11_physics import catalog

HERE=Path(__file__).resolve().parent
SOURCES=[Path(__file__),HERE/"p21_prior.cpp",HERE/"p11_physics.py",HERE/"p11_step.cpp",
         HERE/"p11_family.py",HERE/"p19_bench.py",HERE/"p21_pack.py",
         *[HERE/"deploy"/k for k in ("p17_drive.cpp","p13_core.cpp","p12_core.cpp")]]
SIG={f.name:digest(f) for f in SOURCES}
BANK=catalog("known").astype(np.float64)
PS=(4,15,7,10,11,12)


def native(root):
    path=root/"cache"/"build"
    path.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps(SIG,sort_keys=True).encode()).hexdigest()[:16]
    lib=path/(key+".so")
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fPIC","-shared","-fopenmp",
                        "-I",str(HERE),str(HERE/"p21_prior.cpp"),"-o",str(tmp)],check=True)
        tmp.replace(lib)
    e=ct.CDLL(str(lib))
    e.p21_prior.argtypes=[ct.c_int]+[ct.c_void_p]*6
    e.p21_prior.restype=ct.c_int
    e.rollout.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    e.rollout.restype=None
    return e


def observations(u,count,fresh):
    ok=fresh.astype(bool)
    n=len(u)
    seq=count*np.array([RES[0],.01])
    last=np.maximum.accumulate(np.where(ok,np.arange(1,241),0),axis=1)
    first=np.stack([u[:,0],np.zeros(n)],1)
    a,i=np.concatenate([first[:,None],seq],1)[np.arange(n)[:,None],last].transpose(2,0,1)
    v=1000*np.diff(a,axis=1,prepend=a[:,:1])
    return np.stack([u,a,v,np.full_like(u,.002),~ok,i,np.full_like(u,RES[0]),np.zeros_like(u)],2)


def evidence(delta,valid):
    # For each target, project its vector off all ten other perturbations.
    # A rank-revealing Gram eigensystem avoids a nonzero score for identical columns.
    n=len(delta)
    raw=delta.reshape(n,11,240,2)*valid[:,None,:,None]
    base=raw.reshape(n,11,480)
    out=[]
    for j in range(6):
        other=np.delete(base,j,axis=1)
        # Unit-length columns, including zero for an inactive parameter.
        other=other/np.linalg.norm(other,axis=2,keepdims=True).clip(1e-12)
        gram=other@other.transpose(0,2,1)
        eig,U=np.linalg.eigh(gram)
        a=(U.transpose(0,2,1)@other)/np.sqrt(eig.clip(1e-10))[:,:,None]
        a*= (eig>1e-10)[:,:,None]
        col=base[:,j:j+1]
        err=col-(col@a.transpose(0,2,1))@a
        out.append(err[:,0].reshape(n,24,20))
    residual=np.stack(out,axis=1)
    info=(residual**2).sum(-1)
    full=(base[:,:6].reshape(n,6,24,20)**2).sum(-1)
    require(np.all(info.sum(-1)<=full.sum(-1)*(1+1e-7)+1e-6),"projection energy")
    return info,full


def predict(e,rx,plan,gain):
    n=len(rx)
    p=np.empty((n,4,16)); x=np.empty((n,4,19)); w=np.empty((n,4)); diff=np.empty((n,11,480))
    hx=rx.copy(order="C")
    valid=hx[:,:,4]==0
    hx[:,:,1:][~valid]=0
    hx[:,:,4]=~valid
    require(BANK.shape==(96,16) and hx.shape==(n,240,8) and hx.dtype==np.float64,"history")
    rc=e.p21_prior(n,*(a.ctypes.data for a in (BANK,hx,p,x,w,diff)))
    require(rc==0 and (p[:,:,7]>=1).all() and (p[:,:,7]<=4).all(),"native")
    np.testing.assert_allclose(w.sum(1),1.,atol=1e-12)
    info,full=evidence(diff,valid)
    cmd=np.ascontiguousarray(plan.repeat(4,0),np.float64)
    g=np.ascontiguousarray(gain.repeat(4,0),np.float64)
    require(cmd.shape==(n*4,7,200) and g.shape==(n*4,7),"menu")
    tr=np.empty((n*4,7,200,9))
    final=np.empty((n*4,7,19)); q=np.empty((n*4,7,200))
    e.rollout(n*4,200,7,1,*(a.ctypes.data for a in (x,p,cmd,g,tr,final,q)))
    gap=p[:,:,6].reshape(-1,1,1)
    twist=tr[...,0]-tr[...,2]
    engage=np.where(gap>0,np.tanh(twist/gap.clip(1e-15)),1.)
    tau=160.*(twist-gap*engage)+.28*engage**2*(tr[...,5]-tr[...,8])
    world=np.stack([q,tr[...,1],tau],-1).reshape(n,4,7,200,3)
    result=dict(rx=rx,info=info,raw_info=full,weights=w,params=p[:,:,PS],world=world)
    require(all(np.isfinite(v).all() for v in result.values()),"nonfinite feature")
    return result


def one(root,e,split,start,block):
    key=f"{split}_{start:04d}"
    path=root/"raw"/(key+".npz")
    dest=root/"cache"/f"{key}_{block}.npz"
    marker=dest.with_suffix(".json")
    if not path.with_suffix(".json").exists():
        return False
    meta=json.loads(path.with_suffix(".json").read_text())
    require(meta["sha"]==digest(path) and meta["packer"]==SIG["p21_pack.py"],"training source")
    require(meta["root"]==dict(train=19122001,dev=19122002)[split] and
            meta["levels"]==["L1","L2","L3b","L4a"] and meta["first"]==start,"split")
    cfg=dict(sig=SIG,source=meta["sha"],key=key,block=block)
    if marker.exists():
        require(json.loads(marker.read_text())==dict(cfg,sha=digest(dest)),"invalid cache")
        return True
    t=time.monotonic()
    with np.load(path,allow_pickle=False) as z:
        sl=slice(block*32,(block+1)*32)
        row=z["key"][sl]
        np.testing.assert_array_equal(row[:,1],np.arange(start+4*block,start+4*block+4).repeat(8))
        u=z["u"][sl].repeat(4,0)
        counts=z["counts"][sl].reshape(-1,240,2)
        rx=observations(u,counts,z["fresh"][sl].repeat(4,0))
        plan=z["plan"][sl].repeat(4,0)
        gain=z["gain"][sl].repeat(4,0)
    x=predict(e,rx,plan,gain)
    if split=="train":
        x["world"]=x["world"][:,:,:,::5,:]
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez(f,**{k:v.astype(np.float32) for k,v in x.items()})
    dest.with_suffix(".tmp").replace(dest)
    store_json(marker,dict(cfg,sha=digest(dest)))
    print(key,block,round(time.monotonic()-t,3),flush=True)
    return True


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,required=True)
    a.add_argument("--jobs",type=int,default=1)
    a.add_argument("--worker",type=int,default=0)
    a.add_argument("--pilot",action="store_true")
    a.add_argument("--wait",action="store_true")
    args=a.parse_args()
    require(0<=args.worker<args.jobs,"shards")
    e=native(args.root)
    if args.pilot:
        require(one(args.root,e,"train",0,0),"pilot unavailable")
    else:
        tasks=[(s,k,j) for s,count in (("train",1024),("dev",256))
               for k in range(0,count,32) for j in range(8)]
        for job in tasks[args.worker::args.jobs]:
            until=time.monotonic()+1800
            while not one(args.root,e,*job):
                require(args.wait and time.monotonic()<until,"missing raw "+str(job))
                time.sleep(3)
        print("PASS",args.worker,flush=True)
