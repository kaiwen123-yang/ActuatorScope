"""Post-hoc T1 control: preserve seven slots and mask only the two negative gains."""
import argparse
from pathlib import Path
import json
import time

import numpy as np

from p13_menu_run import data,inputs,signature,SEED,CUT,METHODS,Engine,sim,episode,CHUNK,N
from study import atomic,digest,encode,heartbeat


def ablation(raw):
    mask = raw["parent"]%4==0
    result = {k:v[mask].copy() for k,v in raw.items()}
    assert (result["gain"][:,1:3]<0).all()
    assert np.array_equal(result["plan"],np.repeat(result["plan"][:,:1],7,1))
    result["gain"][:,1:3]=0.
    assert np.all(result["gain"]>=0)
    return result


def run(out,resume):
    cfg=signature()
    cfg.update(panel="T",parents=32,source=list(cfg["menu"]),menu=[0.,0.,0.,.15,.35,.60,.95],
               post_hoc=True)
    cfg["code"][Path(__file__).name]=sim.digest(Path(__file__))
    out.mkdir(exist_ok=True,parents=True)
    job=dict(config=digest(encode(cfg)),status="running",root=SEED)
    with heartbeat(out,job):
        manifest=out/"manifest.json"
        if manifest.exists() and sim.digest(manifest)!=job["config"]:
            raise ValueError("changed ablation")
        atomic(manifest,encode(cfg))
        eng=Engine(out/"build")
        sim._LIB=eng.lib.rollout
        raw=ablation(data(N))
        for i in (0,8,16,24):
            episode(eng,raw,i,"M",CUT,"signed4_49")
        parts,visible=[],[]
        for start in range(0,256,CHUNK):
            dest=out/f"batch_{start:04d}.npz"
            done=dest.with_suffix(".done")
            tag=dict(config=job["config"],start=start,exit=0)
            if done.exists():
                if not resume or json.loads(done.read_bytes())!=dict(tag,sha=sim.digest(dest)):
                    raise ValueError("changed timing block")
            else:
                batch=[]
                tick=time.monotonic()
                for i in range(start,start+CHUNK):
                    original=int(raw["parent"][i])*8+i%8
                    order=np.random.default_rng([13121603,original]).permutation(len(METHODS))
                    result={}
                    for col in order:
                        result[col]=episode(eng,raw,i,"M",CUT,cfg["methods"][col])
                    batch.append([result[x] for x in range(len(METHODS))])
                arrays={key:np.asarray([[x[j] for x in row] for row in batch])
                        for j,key in enumerate(("trace","truth"))}
                with dest.with_suffix(".partial").open("wb") as f:
                    np.savez(f,**arrays)
                dest.with_suffix(".partial").replace(dest)
                atomic(done,encode(dict(tag,sha=sim.digest(dest))))
                print("T1",start+CHUNK,"/256",round(time.monotonic()-tick,3),"s",flush=True)
            job["last_checkpoint"]=dest.name
            parts.append(sim.digest(dest))
            visible.append(inputs(raw,start))
        atomic(out/"frozen.json",encode(dict(job,status="frozen",outputs=parts,visible=visible,exit=0)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--resume",action="store_true")
    opts=cli.parse_args()
    run(opts.out,opts.resume)
