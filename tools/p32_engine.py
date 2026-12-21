"""Causal replay and online interfaces for 17 or 20 ms control."""
import json,ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
from p31_control import policy,SEEDS,configure
from p31_data import read,inputs
from p31_clock import replay,DU,ctrl,ref
from p32_fork import merged,compile32,clocks,digest,PERIODS
from p32_value import CODE,NAMES,load,packed,predict,dataset
from p32_belief import CODE as BEL
from p26_score import RES

SRC=Path(__file__).with_name("p32_control.cpp")
VERSION={**CODE,**BEL,SRC.name:digest(SRC),Path(__file__).name:digest(Path(__file__))}


@lru_cache(None)
def native(v,h):
    lib=compile32(v,h,"ctrl",merged(h)+SRC.read_text(),VERSION)
    ptr=ct.c_void_p;d=ct.c_double;i=ct.c_int
    lib.values32.argtypes=[i]+[ptr]*5;lib.values32.restype=None
    lib.roll32.argtypes=[i,i,d,d]+[ptr]*16;lib.roll32.restype=None
    lib.begin32.argtypes=[i,d,d]+[ptr]*6;lib.begin32.restype=ptr
    lib.tick32.argtypes=[ptr,i,d,d,ptr];lib.tick32.restype=i
    lib.end32.argtypes=[ptr];lib.end32.restype=None
    return lib


@lru_cache(None)
def rules(u,v,sid):
    inc,th=policy(u,SEEDS[sid])["blind"]
    m=json.loads((RES/"p32_fork.json").read_text())
    assert m["code"]==CODE and m["policy"]==digest(u/"private/policy.json")
    records=[r for r in m["models"] if r["seed"]==SEEDS[sid]]
    out={}
    for r in records:
        net=packed(load(v,r))
        out[r["name"]]=(2,th,r["cal"]["cut"],inc,net)
    _,_,cut,_,net=out["whole"]
    out["repeat"]=(3,th,cut,inc,net)
    out["inc"]=(1,th,cut,inc,net)
    out["base"]=(0,th,cut,inc,net)
    return out


def execute(v,h,values,rule,src,late=None,force=None):
    n=len(values[0]);m=(199//h)+1
    kind,th,cut,inc,net=rule
    assert src.shape==(n,m) and np.all(src<np.arange(m)*h) and src.min()>=-1
    if late is None:late=np.zeros((n,m),"u1")
    if force is None:force=np.full((n,2),-1,np.int32)
    assert late.shape==(n,m) and force.shape==(n,2) and (force[:,1]<7).all()
    assert ((force[:,0]==-1)|(force[:,1]>=0)).all()
    q=[np.ascontiguousarray(a,dtype=t) for a,t in zip((src,late,force),(np.int32,"u1",np.int32))]
    y=np.empty((n,6));ids=np.empty((n,m),"u1");base=np.empty_like(ids)
    assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in values)
    native(v,h).roll32(n,kind,th,cut,*(x.ctypes.data for x in [inc,net,*values,*q,y,ids,base]))
    assert np.isfinite(y).all() and y.min()>=0 and np.array_equal(ids==7,late) and ids.max()<=7
    if kind==2 and force.max()<0:assert (ids!=base).sum(1).max()<=1
    return y,ids,base


def recheck(root,vals,h,ids,y):
    target,cut,p,mech,ext=vals[3:]
    cmd=target[:,0];commands=[]
    for j,pick in enumerate(ids.T):
        cmd=np.where(pick==7,cmd,target[:,j*h]+DU[np.minimum(pick,6)])
        commands.append(cmd)
    u=np.stack(commands,1)[:,np.arange(200)//h]
    traj,_,aux=ctrl.rollout(ref.build(root/"fresh",True),cut,p,mech,ext,u[:,None],np.zeros((len(p),1)),64)
    err=1000*(traj[:,0,:,4]-target)
    q=np.sqrt((err**2).mean(1))
    i=np.abs(traj[:,0,:,2]).max(1);tau=np.abs(traj[:,0,:,3]).max(1);sat=aux[:,0,:,2].mean(1)
    np.testing.assert_allclose(y,np.stack([q+2*i+2*tau+10*sat,q,i,tau,sat,np.abs(err).max(1)],1),
                               atol=2.e-9,rtol=1.e-10)
    return traj[:,0]


def check(u,v):
    configure(5101)
    x,a,y,_,_=dataset(v,u,["diagnosis"])
    a=a.astype(np.int32)
    rec=json.loads((RES/"p32_fork.json").read_text())
    for h in PERIODS:
        for model in rec["models"]:
            net=load(v,model);buf=packed(net)
            pick,score=predict(net,x,a)
            p=np.empty_like(a);cost=np.empty(len(a))
            native(v,h).values32(len(a),*(z.ctypes.data for z in [buf,x,a,p,cost]))
            np.testing.assert_array_equal(p,pick);np.testing.assert_allclose(cost,score,atol=1e-9)
        with np.load(v/"cache"/f"reach_diagnosis_0000_{h}.npz") as z:
            raw=read(u,"diagnosis",0);ix=z["first"][:16]
            vals=[np.ascontiguousarray(t[ix]) for t in inputs(raw,0)]
            rule=rules(u,v,0)["inc"];src=z["source"][:16];late=z["miss"][:16]
            result,ids,_=execute(v,h,vals,rule,src,late)
            np.testing.assert_array_equal(ids,z["ids"][:16])
            np.testing.assert_allclose(result[:,0],z["actual"][:16],rtol=1.e-10)
            for c in range(2):
                for j in range(7):
                    y,ids,_=execute(v,h,vals,rule,src,late,np.column_stack([z["windows"][:16,c],np.full(16,j)]))
                    np.testing.assert_allclose(y[:,0],z["y"][:16,c,j,2],atol=2.e-5,rtol=1.e-6)
        print("PASS",h,"9 neural heads, 16 prefixes, all 224 forced continuations")


if __name__=="__main__":
    import sys
    check(*map(Path,sys.argv[1:]))
