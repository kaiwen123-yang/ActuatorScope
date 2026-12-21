"""Five frozen posteriors, same proposal library, paired seven-suffix and rolling tests."""
import argparse,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p32_belief import features,score,batch,reconstruct,plain_integrate,labels,pc,norm,FIELDS,CODE as BEL
from p32_engine import VERSION,execute,inputs,rules,recheck,read,clocks
from p33_inputs import SPEC,ID,PLAN,prior
from p33_fit import configure,SEEDS,MODES,infer,old,params,digest,store_json,load,CODE as FIT
from p26_score import RES
from unittest.mock import patch

NAMES=["weight","joint",*MODES]
LABELS=FIELDS+["gain_log","inertia_log","friction_log"]
CODE={**BEL,**VERSION,**FIT,"p33_inputs.py":ID,Path(__file__).name:digest(Path(__file__))}


@lru_cache(None)
def networks(c,v,z):
    return [[old.load(c,v,k,s) if k in NAMES[:2] else load(c,z,k,s)
            for s in SEEDS] for k in NAMES]


@torch.inference_mode()
def beliefs(x,obs,models):
    arr=[]
    for k,group in zip(NAMES,models):
        vals=[]
        for net in group:
            w,step=(old.infer(net,obs,k) if k in NAMES[:2] else infer(net,obs,k))
            vals.append((norm(w),step.numpy()))
        arr.append(vals)
    return tuple(np.stack([[v[i] for v in group] for group in arr]) for i in (0,1))


def compose(x,a,raw,w,step):
    r=raw["par"][:,4:]
    if np.max(np.abs(step))==0:
        return [np.ascontiguousarray(raw[k]) for k in ("state","par")]+[np.ascontiguousarray(w)]
    upd=params(dict(extra=r),step)
    new=reconstruct(pc.native(x),a["rx"],upd)[0]
    return [np.ascontiguousarray(t) for t in (np.concatenate([raw["state"][:,:4],new],1),
              np.concatenate([raw["par"][:,:4],upd],1),w)]


def config(z,key,j):
    return dict(load=key,start=j,code=CODE,source=digest(z/"cache"/f"{key}_{j:04d}.json"),
           fit=digest(z/"private/worlds.json"),previous=digest(RES/"p32_world.json"))


def block(job):
    x,d,b,c,u,v,z,k,j,clock=job;configure(5101)
    f=z/"cache"/f"trial_{k}_{j:04d}.npz";cfg=config(z,k,j)
    if f.with_suffix(".json").exists():
        assert json.loads(f.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(f))
        return j
    models=networks(c,v,z)
    with patch.dict(prior.SPEC,SPEC,clear=True),prior.setup():
        root=prior.source.where(v,z,k)
        a=batch(root,"fresh",j)
        raw=read(z,k,j)
        parts=[]
        for i in range(0,256,16):
            obs=features(x,d,b,old.slice_data(a,slice(i,i+16)))
            np.testing.assert_array_equal(obs["extra"],raw["par"][i:i+16,4:])
            parts.append(beliefs(x,obs,models))
        w,step=[np.concatenate([p[q] for p in parts],axis=2) for q in (0,1)]
        assert w.shape==(5,3,256,8) and step.shape==(5,3,256,4,6)
        assert not step[0].any() and not step[2,...,3:].any() and not step[3,...,:3].any()
        np.testing.assert_allclose(w.sum(-1),1.)
        # Outcomes are loaded only once the neural outputs have been frozen.
        truth=labels(root,"fresh",j)
    pre=plain_integrate(x,a,a["p"])
    src=clock[(j*8+np.arange(256))%72]
    out=[]
    for i,name in enumerate(NAMES):
        for sid in range(3):
            state,p,weights=compose(x,a,raw,w[i,sid],step[i,sid])
            post=plain_integrate(x,a,p[:,4:])
            error=score(np.concatenate([pre,post],1),weights,p,truth)
            diff=np.abs(np.log(p[:,:,[0,4,15]]/raw["truep"][:,None,[0,4,15]]))
            err=np.column_stack([error,np.einsum("bw,bwk->bk",weights,diff)])
            vals=[state,p,weights,*inputs(raw,sid)[3:]]
            y,ids,_=execute(v,20,vals,rules(u,v,sid)["base"],src)
            if not j and not sid:recheck(root,vals,20,ids,y)
            out.append((err.astype("f"),y.astype("f"),ids))
    data={n:np.stack([r[i] for r in out]).reshape(5,3,256,-1) for i,n in enumerate(("errors","metrics","choices"))}
    np.savez_compressed(f,**data,steps=step,weights=w)
    store_json(f.with_suffix(".json"),dict(cfg=cfg,sha=digest(f)))
    print("PASS",k,j,flush=True)
    return j


def get(z,k,j,fields):
    f=z/"cache"/f"trial_{k}_{j:04d}.npz"
    assert json.loads(f.with_suffix(".json").read_text())==dict(cfg=config(z,k,j),sha=digest(f))
    with np.load(f,allow_pickle=False) as r:return [r[k] for k in fields]


def main(x,d,b,c,u,v,z,jobs):
    assert json.loads((v/"private/worlds.json").read_text())==json.loads((RES/"p32_world.json").read_text())["models"]
    clock=clocks(b,20)
    tasks=[(x,d,b,c,u,v,z,k,j,clock) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(jobs) as pool:assert list(pool.map(block,tasks))==[r[-2] for r in tasks]
    names=["errors","metrics","choices"]
    rows=[get(z,t[-3],t[-2],names) for t in tasks]
    data={k:np.stack([np.concatenate([r[i] for r in rows[s:s+8]],2) for s in (0,8,16)]) for i,k in enumerate(names)}
    f=z/"export/p33_models.npz";assert not f.exists()
    # Store matched physical-parent statistics and retain per-segment decisions and action errors.
    np.savez_compressed(f,errors=data["errors"].reshape(3,5,3,256,8,11).astype(float).mean(4),
      action=data["errors"][...,0],metrics=data["metrics"],choices=data["choices"],src=clock)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=CODE,hardware=False,period=20,plan=digest(PLAN),
        names=NAMES,fields=LABELS,loads=SPEC,seeds=list(SEEDS),models=json.loads((z/"private/worlds.json").read_text()),
        previous=digest(RES/"p32_world.json"),inputs=[digest(z/"cache"/f"trial_{k}_{j:04d}.json") for k in SPEC for j in range(0,256,32)]))
    print("PASS joint, split, local and reference controllers",data["metrics"].shape)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","v","z"):cli.add_argument(k,type=Path)
    cli.add_argument("--jobs",type=int,default=9)
    a=cli.parse_args()
    main(a.x,a.d,a.b,a.c,a.u,a.v,a.z,a.jobs)
