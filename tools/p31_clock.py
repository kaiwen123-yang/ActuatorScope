"""Offline stress using fixed observed cadences and missed-slot masks. No device access."""
import argparse,ctypes as ct,json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import p19_reference as ref
import p31_control as ctrl
from p31_data import compile_lib,inputs,read
from p31_fit import configure,digest,store_json,SEEDS
from p31_cadence import trace,SIGN,DU
from p26_score import ROOT,RES

CPP=Path(__file__).with_suffix(".cpp")
CODE={**SIGN,CPP.name:digest(CPP),Path(__file__).name:digest(Path(__file__))}
PLAN=ROOT/"experiments/phase1/p31_clock_plan.md"
POLICIES=["base","risk","blind","risk_wait","blind_wait"]
MODES=["ideal","arrival","post","busy"]


@lru_cache(None)
def library(u):
    fn=compile_lib(u,CPP,CODE).hold31
    fn.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*14
    fn.restype=None
    return fn


def schedule(b):
    records=trace(b/"ak")
    src=[]
    for n in range(72):
        ns=records[n%9][2]
        start=(n*31)%(len(ns)-20)
        arr=(ns[start:start+16]-ns[start])*1.e-6+(n*7%20+1)
        src.append([max(-1,int(np.floor(arr[arr<=t][-1]-2))) if (arr<=t).any() else -1
                     for t in range(0,200,17)])
    src=np.array(src,dtype=np.int32)
    out=[];versions={}
    for k in ("post","busy","confirm"):
        f=RES/f"p31_{k}.npz";versions[k]=digest(f)
        assert versions[k]==json.loads(f.with_suffix(".json").read_text())["sha"]
        if k=="confirm":break
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["fresh"],np.diff(src,axis=1,prepend=-1)>0)
            out.append((z["timing"][:,:,2]>17).astype("u1"))
    ideal=np.maximum(-1,np.arange(12,dtype=np.int32)*17-2)
    masks=np.stack([np.zeros_like(out[0])]*2+out)
    sources=np.stack([np.tile(ideal,(72,1)),src,src,src])
    assert sources.dtype==np.int32 and (sources<np.arange(12)*17).all()
    return sources,masks,versions


def replay(root,v,y,ids):
    target,cut,p,mech,ext=v[3:]
    command=target[:,0].copy()
    cmds=[]
    for j,a in enumerate(ids.T):
        command=np.where(a==7,command,target[:,17*j]+DU[np.minimum(a,6)])
        cmds.append(command)
    u=np.stack(cmds,1)[:,np.arange(200)//17]
    z,_,aux=ctrl.rollout(ref.build(root/"fresh",True),cut,p,mech,ext,u[:,None],np.zeros((len(p),1)),64)
    err=1000.*(z[:,0,:,4]-target)
    q=np.sqrt((err**2).mean(1))
    peak=np.abs(z[:,0,:,2]).max(1);tau=np.abs(z[:,0,:,3]).max(1);sat=aux[:,0,:,2].mean(1)
    np.testing.assert_allclose(y,np.stack([q+2*peak+2*tau+10*sat,q,peak,tau,sat,np.abs(err).max(1)],1),
                               atol=2.e-9,rtol=1.e-10)


def job(task):
    u,sid,j,sources,masks=task
    configure(SEEDS[sid])
    v=inputs(read(u,"replica",j),sid)
    n=len(v[0])
    v[-1][:,68:136]+=.3*(1.-2.*(((np.arange(n)//8+j)//4)%2))[:,None]
    nets=ctrl.policy(u,SEEDS[sid])
    idx=(j*8+np.arange(n))%72
    allrows=[]
    for h in range(4):
        src=np.ascontiguousarray(sources[h,idx])
        late=np.ascontiguousarray(masks[h,idx])
        rows=[]
        for i,k in enumerate((2,3,7,3,7)):
            _,method,threshold,buf=ctrl.args_for(k,nets)
            y=np.empty((n,6))
            picks=np.empty((n,12),dtype="u1");base=np.empty_like(picks)
            library(u)(n,method,2 if i>=3 else 0,threshold,*(a.ctypes.data for a in
                           [buf,*v,src,late,y,picks,base]))
            assert np.isfinite(y).all() and y.min()>=0 and picks.max()<=7
            np.testing.assert_array_equal(picks==7,late)
            if j==sid==0:replay(u/"roots/replica/dense",v,y,picks)
            rows.append((y,picks,base))
        allrows.append(rows)
    print("PASS",sid,j,flush=True)
    return tuple(np.stack([np.stack([t[k] for t in r]) for r in allrows]) for k in range(3))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("b",type=Path);p.add_argument("u",type=Path)
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    src,mask,versions=schedule(a.b)
    fitted=digest(a.u/"private/policy.json")
    prior=json.loads((RES/"p31_confirm.json").read_text())
    assert fitted==prior["fitted"]
    assert prior["source"]==[digest(a.u/"cache"/f"replica_{j:04d}.json") for j in range(0,256,32)]
    library(a.u)
    jobs=[(a.u,sid,j,src,mask) for sid in range(3) for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:out=list(pool.map(job,jobs))
    vals,ids,base=[np.stack([np.concatenate([v[k] for v in out[i:i+8]],axis=2)
                   for i in (0,8,16)],axis=1) for k in range(3)]
    with np.load(RES/"p31_confirm.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["metrics"][1,:,:3,:,:6],vals[0,:,:3].astype("f"))
        np.testing.assert_array_equal(z["choices"][1,:,:3],ids[0,:,:3])
    f=a.u/"export/p31_clock.npz";assert not f.exists()
    np.savez_compressed(f,metrics=vals.astype("f"),choices=ids,anchors=base,src=src,missed=mask)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=CODE,hardware=False,seed=31122103,
           sources=versions,fitted=fitted,plan=digest(PLAN),models=POLICIES,modes=MODES,seeds=list(SEEDS)))
    print("PASS clock masks and ideal equivalence",vals.shape)
