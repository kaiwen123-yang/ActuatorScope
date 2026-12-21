"""Held new roots for calibrated veto and same-command delayed measurement replay."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse,json
import numpy as np
import torch
import p33_trace as trace
import p33_risk as veto
from p33_models import compose,features,old,load,infer,norm,CODE as MODELS
from p33_fresh import SPEC,PLAN,source
from p33_propose import read,inputs,e,pair,SEEDS
from p26_model import batch,slice_data
from p32_tables import sha,RES
from p19_bench import store_json

CODE={**MODELS,**veto.CODE,**trace.CODE,**{k:sha(Path(__file__).with_name(k)) for k in ("p33_fresh.py","p33_repeat.py")}}
NAMES=["weight","both","weight_correct","both_correct"]


@lru_cache(None)
def nets(c,v,z):
    return [[old.load(c,v,"weight",s),load(c,z,"both",s)] for s in SEEDS]


@torch.inference_mode()
def beliefs(x,d,b,c,v,z,a,raw):
    models=nets(c,v,z);out=[]
    for i in range(0,256,16):
        obs=features(x,d,b,slice_data(a,slice(i,i+16)))
        np.testing.assert_array_equal(obs["extra"],raw["par"][i:i+16,4:])
        ws=[];steps=[]
        for weight,both in models:
            w,_=old.infer(weight,obs,"weight")
            p,delta=infer(both,obs,"both")
            ws.append(np.stack([norm(w),norm(p)]));steps.append(delta.numpy())
        out.append((np.stack(ws),np.stack(steps)))
    return np.concatenate([r[0] for r in out],2),np.concatenate([r[1] for r in out],1)


def one(job):
    x,d,b,c,u,v,z,key,j,src=job;e.configure(5101)
    loc=z/"fresh"
    with patch.dict(source.prior.SPEC,SPEC,clear=True),source.prior.setup():
        root=source.prior.source.where(v,loc,key)
        a=batch(root,"fresh",j)
        r=read(loc,key,j)
    w,delta=beliefs(x,d,b,c,v,z,a,r)
    rec=json.loads((z/"private/gate.json").read_text())
    assert rec["code"]==veto.CODE
    results=[]
    for sid in range(3):
        oldvals=inputs(r,sid)
        gate=pair(z,u,v,sid,oldvals,src,j==0)
        scores=veto.predict(veto.load(z,rec["models"][sid]),gate["x"])
        new=compose(x,a,r,w[sid,1],delta[sid])+oldvals[3:]
        weight=[*oldvals[:2],np.ascontiguousarray(w[sid,0]),*oldvals[3:]]
        pol=e.rules(u,v,sid)["six"];rows=[]
        for mode in (0,2):
            for inp in (weight,new):
                y,ids,err,post=trace.run(z,pol,inp,src,mode)
                if not j and not sid:
                    e.recheck(root,inp,20,ids,y)
                    if mode==0:
                        ref=e.execute(v,20,inp,pol,src)
                        np.testing.assert_array_equal(ids,ref[1])
                        np.testing.assert_array_equal(y,ref[0])
                rows.append((y.astype("f"),ids,err.reshape(32,8,10,5).mean(1).astype("f")))
        results.append(dict(metrics=gate["metrics"],actions=gate["actions"],scores=scores,on=gate["on"],tick=gate["tick"],
          control=np.stack([t[0] for t in rows]),choice=np.stack([t[1] for t in rows]),trace=np.stack([t[2] for t in rows])))
    print("PASS",key,j,flush=True)
    return {k:np.stack([r[k] for r in results]) for k in results[0]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","v","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=12);q=p.parse_args()
    frozen=json.loads((RES/"p33_gate.json").read_text())
    assert sha(q.z/"private/gate.json")==frozen["lock"]
    assert sha(PLAN)=="0b099550720a758b9ed0424dd60144cbf59057cea852167535743ca3df7250bc"
    assert json.loads((q.z/"private/worlds.json").read_text())==json.loads((RES/"p33_models.json").read_text())["models"]
    clock=e.clocks(q.b,20)
    jobs=[(q.x,q.d,q.b,q.c,q.u,q.v,q.z,k,j,clock[(j*8+np.arange(256))%72]) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(q.jobs) as pool:rows=list(pool.map(one,jobs))
    data={k:np.stack([np.concatenate([r[k] for r in rows[i:i+8]],axis=1 if k in ("scores","on","tick") else 2)
                       for i in (0,8,16)]) for k in rows[0]}
    f=q.z/"export/p33_repeat.npz";assert not f.exists()
    np.savez_compressed(f,**data)
    store_json(f.with_suffix(".json"),dict(sha=sha(f),code=CODE,hardware=False,plan=sha(PLAN),
         source={k:sha(RES/f"p33_{k}.json") for k in ("gate","models")},seeds=list(SEEDS),names=NAMES,loads=SPEC,
         inputs=[sha(q.z/"fresh/cache"/f"{k}_{j:04d}.json") for k in SPEC for j in range(0,256,32)]))
    print("PASS new frozen comparisons",data["control"].shape)
