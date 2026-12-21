"""New P31 rolling evaluation. Separate timed native fast path and training exports."""
import argparse,json,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from p19_bench import digest,store_json,rollout
import p19_reference as ref
from p26_train import configure
from p31_inputs import SPECS,where
from p31_prepare import read
from p31_data import compile_lib,inputs,data
from p31_fit import CODE,MODES,SEEDS,load,packed,flatten,scores

SRC=Path(__file__).with_suffix(".cpp")
VERSION={**CODE,Path(__file__).name:digest(Path(__file__)),SRC.name:digest(SRC)}
NAMES=["track","iq_sat","base","risk","value","raw","one","blind","fixed","base20","risk20"]
METHOD=[0,1,2,3,4,5,6,7,8,2,3]
AGE=[2]*9+[20,20]
FIELDS=["total","track","peak_iq","peak_shaft","saturation","max_error","overrides","changes","nonzero"]


@lru_cache(None)
def native(u):
    lib=compile_lib(u,SRC,VERSION)
    lib.run31.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*12
    lib.run31.restype=None
    lib.timing31.argtypes=[ct.c_int]*4+[ct.c_double]+[ct.c_void_p]*11
    lib.timing31.restype=None
    lib.heads31.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    lib.heads31.restype=None
    return lib


def policy(u,s):
    m=json.loads((u/"private/policy.json").read_text())
    assert m["code"]==CODE
    rec={t["mode"]:t for t in m["models"] if t["seed"]==s}
    return {k:(packed(load(u,v)),float(v["cal"]["cut"])) for k,v in rec.items()}


def args_for(idx,nets):
    k=METHOD[idx]
    buf,cut=nets["one" if k==6 else ("blind" if k==7 else "three")]
    assert buf.dtype==np.float64 and buf.shape==(1763,)
    return AGE[idx],k,cut,buf


def run(u,v,nets,idx):
    n=len(v[0])
    age,method,cut,buf=args_for(idx,nets)
    result=np.empty((n,9));ids=np.empty((n,12),dtype="u1");base=np.empty_like(ids)
    native(u).run31(n,age,method,cut,*(q.ctypes.data for q in [buf,*v,result,ids,base]))
    assert np.isfinite(result).all() and result.min()>=0. and ids.max()<7 and base.max()<7
    return result,ids,base


def timed(u,v,nets,idx,reps):
    n=len(v[0]);age,method,cut,buf=args_for(idx,nets)
    elapsed=np.zeros((reps,n,12));ids=np.empty_like(elapsed,dtype="u1")
    native(u).timing31(n,reps,age,method,cut,*(q.ctypes.data for q in [buf,*v,elapsed,ids]))
    return elapsed,ids


def replay(root,v,result,ids):
    target,cut,params,mech,ext=v[3:]
    n=len(cut)
    t=np.arange(200)//17
    du=np.array([0.,-.024,.024,-.055,.055,-.094,.094])
    cmd=target[:,17*t]+du[ids[:,t]]
    y,_,aux=rollout(ref.build(root/"fresh",True),cut,params,mech,ext,cmd[:,None],np.zeros((n,1)),64)
    error=1000.*(y[:,0,:,4]-target)
    q=np.sqrt((error**2).mean(1));p=np.abs(y[:,0,:,2]).max(1)
    shaft=np.abs(y[:,0,:,3]).max(1);sat=aux[:,0,:,2].mean(1)
    np.testing.assert_allclose(result[:,:6],np.column_stack([q+2*p+2*shaft+10*sat,q,p,shaft,sat,
                           np.abs(error).max(1)]),atol=2.e-9,rtol=1.e-10)


def checks(u,t):
    configure(5101)
    rec=json.loads((u/"private/policy.json").read_text())
    d=data(u,"diagnosis")
    x,a,target=flatten(d)
    a=a.astype(np.int32);n=len(a)
    for r in rec["models"]:
        k=r["mode"]
        model=load(u,r)
        buf=packed(model)
        for flag,(j,val) in enumerate(scores(model,x,a,k)):
            ids=np.empty(n,dtype=np.int32);cost=np.empty(n)
            native(u).heads31(n,int(k=="blind"),flag,*(q.ctypes.data for q in (buf,x,a,ids,cost)))
            np.testing.assert_allclose(cost,val,rtol=2.e-10,atol=1.e-9)
            np.testing.assert_array_equal(ids,j)
    print("PASS 9 native heads x value/risk x",n,"independent reached states")
    raw=read(u,"diagnosis",0)
    v=inputs(raw,0,slice(0,16));nets=policy(u,5101)
    root=where(t,u,"diagnosis")
    for i in range(len(NAMES)):
        result,ids,_=run(u,v,nets,i)
        replay(root,v,result,ids)
        test=[t.copy() for t in v];test[-1][:,83:]+=.25
        np.testing.assert_array_equal(run(u,test,nets,i)[1][:,:5],ids[:,:5])
        elapsed,selected=timed(u,v,nets,i,1)
        np.testing.assert_array_equal(selected[0],ids)
    print("PASS 11 policies, split replay equivalence, prefix and timed parity")


def one(job):
    t,u,name,j,sid=job
    configure(SEEDS[sid])
    root=where(t,u,name)
    raw=read(u,name,j);v=inputs(raw,sid)
    nets=policy(u,SEEDS[sid])
    rows=[];choices=[];anchors=[]
    for i in range(len(NAMES)):
        result,ids,base=run(u,v,nets,i)
        if not j and not sid:replay(root,v,result,ids)
        rows.append(result);choices.append(ids);anchors.append(base)
    print(name,j,sid,flush=True)
    return np.stack(rows),np.stack(choices),np.stack(anchors),raw["truep"][:,4]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("t",type=Path);p.add_argument("u",type=Path)
    p.add_argument("--jobs",type=int,default=12);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    native(a.u)
    if a.check:checks(a.u,a.t);raise SystemExit
    jobs=[(a.t,a.u,name,j,sid) for name in SPECS for sid in range(3) for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as workers:r=list(workers.map(one,jobs))
    out={}
    for key,j in (("metrics",0),("choices",1),("anchors",2)):
        v=np.stack([np.concatenate([x[j] for x in r[i:i+8]],axis=1) for i in range(0,len(r),8)])
        v=v.reshape(4,3,*v.shape[1:])
        out[key]=v.astype("f") if j==0 else v
    inertia=np.stack([np.concatenate([x[3] for x in r[i:i+8]]) for i in range(0,len(r),24)])
    f=a.u/"export/p31_control.npz"
    assert not f.exists()
    np.savez_compressed(f,inertia=inertia,**out)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=VERSION,names=NAMES,
      fields=FIELDS,seeds=list(SEEDS),loads=list(SPECS),roots=SPECS,hardware=False,
      fitted=digest(a.u/"private/policy.json"),inputs=[digest(a.u/"cache"/f"{k}_{j:04d}.json")
                for k in SPECS for j in range(0,256,32)]))
    print("PASS all rolling comparisons",out["metrics"].shape)
