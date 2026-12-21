"""Frozen initialization for paired policies. Labels enter only after all beliefs are built."""
import argparse,json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import numpy as np
import p21_cache as pc
from p25_prepare import reconstruct
from p26_model import batch,slice_data,plain_integrate
from p26_core import labels
from p27_features import simulate
from p28_eval import norm
from p30_pool import proposals
from p31_prepare import read,CODE as ORIG
from p32_inputs import SPEC,setup,source,ID
from p32_fit import CODE as FIT,SEEDS,MODES,digest,store_json,configure,load,infer,params

CODE={**FIT,**ORIG,"p32_inputs.py":ID,Path(__file__).name:digest(Path(__file__))}
FIELDS=["action_mrad","angle_mrad","current_A","shaft_Nm","lag_mae","filter_mae","speed_log","accel_log"]
ORDER=["prior","weight","joint"]


@lru_cache(None)
def networks(c,v):
    return [[load(c,v,k,s) for s in SEEDS] for k in MODES]


def features(x,d,b,a):
    bank=proposals(x,b,a["rx"],a["p"],a["extra"])
    q={k:a[k] for k in ("rx","p","w","info")}
    q.update(extra=bank["impact_extra"],errors=bank["impact_errors"])
    n=len(q["p"])
    q["hist"]=simulate(d,dict(q,plan=np.zeros((n,7,200)),gain=np.zeros((n,7))),5)["hist"]
    return q


@torch.inference_mode()
def posterior(x,obs,net,mode):
    w,z=infer(net,obs,mode)
    extra=params(obs,z.numpy()) if mode=="joint" else obs["extra"]
    states=reconstruct(pc.native(x),obs["rx"],extra)[0]
    return norm(w),extra,states,z.numpy()


def score(paths,weights,par,truth):
    out=np.einsum("bw,bwktc->bktc",weights,paths)
    err=out-truth["y"]
    rms=lambda z:np.sqrt((z*z).mean((1,2)))
    motion=rms(err[:,1:,:,0]-err[:,:1,:,0])*1000.
    point=np.sqrt((err**2).mean((1,2)))*[1000,1,1]
    target=truth["theta"][:,None,2:]
    diff=np.abs(par[:,:,[7,10]]-target[:,:,:2])
    log=np.abs(np.log(par[:,:,11:13]/target[:,:,2:4]))
    param=np.einsum("bw,bwc->bc",weights,np.concatenate([diff,log],2))
    return np.column_stack([motion,point,param])


def build(task):
    x,d,b,c,t,v,key,j=task
    configure(5101)
    with setup():
        root=source.where(t,v,key)
        a=batch(root,"fresh",j)
        raw=read(v,key,j)
        out=v/"cache"/f"belief_{key}_{j:04d}.npz"
        cfg=dict(code=CODE,key=key,start=j,source=digest(v/"cache"/f"{key}_{j:04d}.json"),
                 fits=digest(v/"private/worlds.json"))
        if out.with_suffix(".json").exists():
            assert json.loads(out.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(out))
            return j
        nets=networks(c,v)
        beliefs=[]
        for start in range(0,256,16):
            part=slice_data(a,slice(start,start+16));obs=features(x,d,b,part)
            np.testing.assert_array_equal(obs["extra"],raw["par"][start:start+16,4:])
            z=[[posterior(x,obs,net,k) for net in netlist] for k,netlist in zip(MODES,nets)]
            beliefs.append([np.stack([[h[i] for h in group] for group in z]) for i in range(4)])
        w,p,s,step=[np.concatenate([row[i] for row in beliefs],axis=2) for i in range(4)]
        assert w.shape==(2,3,256,8) and step.shape==(2,3,256,4,6)
        np.testing.assert_allclose(w.sum(-1),1.)
        assert (step[0]==0.).all() and np.abs(step[1]).max()>0
        np.testing.assert_allclose(s[0,0],raw["state"][:,4:],atol=1.e-10)
        # Evaluate original seven planned suffixes independently from rolling tests.
        truth=labels(root,"fresh",j)
        first=plain_integrate(x,a,a["p"])
        fixed=plain_integrate(x,a,raw["par"][:,4:])
        values=[]
        for i in range(3):
            row=[]
            for sid in range(3):
                pp=raw["par"] if i<2 else np.concatenate([a["p"],p[1,sid]],1)
                weights=raw["weights"][sid] if i==0 else w[i-1,sid]
                post=fixed if i<2 else plain_integrate(x,a,p[1,sid])
                row.append(score(np.concatenate([first,post],1),weights,pp,truth))
            values.append(np.stack(row))
        values=np.stack(values)
        assert values.shape==(3,3,256,8) and np.isfinite(values).all()
        np.savez_compressed(out,weights=w,state=s[1],par=p[1],errors=values,step=step[1])
        store_json(out.with_suffix(".json"),dict(cfg=cfg,sha=digest(out)))
        print("PASS",key,j,flush=True)
        return j


def get(v,key,j):
    f=v/"cache"/f"belief_{key}_{j:04d}.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert meta["cfg"]==dict(code=CODE,key=key,start=j,source=digest(v/"cache"/f"{key}_{j:04d}.json"),
                               fits=digest(v/"private/worlds.json")) and meta["sha"]==digest(f)
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def scenario(raw,z,mode,sid):
    d=dict(raw)
    if mode:d["weights"]=z["weights"][mode-1]
    if mode==2:
        for k in ("state","par"):d[k]=np.concatenate([raw[k][:,:4],z[k][sid]],1)
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","v"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=8);a=p.parse_args()
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.v,k,j) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as ex:assert list(ex.map(build,tasks))==[t[-1] for t in tasks]
    out=[];moves=[];sign=[]
    for key in SPEC:
        rows=[];z=[]
        for j in range(0,256,32):
            signs=a.v/"cache"/f"belief_{key}_{j:04d}.json"
            b=get(a.v,key,j);rows.append(b["errors"]);z.append(np.abs(b["step"]).mean(2))
            sign.append(digest(signs))
        out.append(np.concatenate(rows,2));moves.append(np.concatenate(z,1))
    f=a.v/"export/p32_world.npz";assert not f.exists()
    np.savez_compressed(f,errors=np.stack(out).astype("f"),moves=np.stack(moves).astype("f"))
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=CODE,hardware=False,fields=FIELDS,order=ORDER,
            loads=SPEC,inputs=sign,models=json.loads((a.v/"private/worlds.json").read_text()),
            plan=digest(Path(__file__).parents[1]/"experiments/phase1/p32_protocol.md")))
    print("PASS 24 blocks all worlds")
