"""AS-P13CM. Reuse P13C's frozen controller and clocks on the P13HM free-motion menu."""
import argparse
from pathlib import Path
import json
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from p13_run import (METHODS,PROFILES,FIELDS,CHUNK,
                     Engine,episode,compute,sim,SOURCE,LEGACY,FLAGS,HERE)
from study import atomic, encode, digest, heartbeat
import p13_contact_menu as m

SEED=13121652
CUT=200
N=128


def data(n):
    if n not in (4,128):
        raise ValueError("only the four-parent prefix or the registered 128 parents")
    ids=np.arange(n)
    raw=m.raw(ids,SEED)
    d={k:raw[k] for k in ("rx","plan","gain","ref","cut","params")}
    d["parent"]=ids.repeat(8)
    with patch.object(m.hp,"SEED",SEED),patch.object(m.hp,"SIZE",4096):
        rows=[m.hp.independent_design(int(i),SEED) for i in ids]
    issued=np.concatenate([row[0] for row in rows])
    np.testing.assert_array_equal(issued,d["rx"][:,:,0])
    d["committed"]=issued[:,CUT:].copy()
    t1=(d["parent"]%4)==0
    assert tuple(m.MENU)==(0.,-.4,-.2,.15,.35,.60,.95)
    np.testing.assert_array_equal(d["gain"][t1],np.tile(m.MENU,(int(t1.sum()),1)))
    assert not d["gain"][~t1].any()
    for i in ids[3::4]:
        sl=slice(8*i,8*i+8)
        obs=d["rx"][sl].copy()
        obs[:,177:,1:]=np.nan
        _,_,r,_,_,width,order=rows[i]
        cmd,g=m.menu(4,r,width,order,obs)
        np.testing.assert_array_equal(cmd,d["plan"][sl])
        np.testing.assert_array_equal(g,d["gain"][sl])
    return d


def inputs(raw,begin):
    import hashlib
    h=hashlib.sha256()
    for k in ("rx","plan","gain","ref","committed"):
        h.update(raw[k][begin:begin+CHUNK].tobytes())
    return h.hexdigest()


def signature():
    files=[SOURCE,LEGACY,sim.SRC,Path(sim.__file__),Path(__file__),HERE/"p13_runtime.py",
           HERE/"p13_data.py",HERE/"p13_run.py",Path(m.__file__),Path(m.hp.__file__),
           Path(m.h.__file__),Path(sys.modules["p12_gate"].__file__),
           Path(sys.modules["p11_physics"].__file__)]
    return dict(panel="M",parents=N,root=SEED,menu=list(m.MENU),cut=CUT,threads=4,
                code={p.name:sim.digest(p) for p in files},methods=list(METHODS),
                profiles=list(PROFILES),fields=list(FIELDS),python=platform.python_version(),
                numpy=np.__version__,flags=FLAGS,compiler=subprocess.check_output(
                  ["g++","-dumpfullversion"],text=True).strip(),hardware=False,calibration=False)


def run(out,n,resume):
    out.mkdir(exist_ok=True,parents=True)
    cfg=signature()
    job=dict(config=digest(encode(cfg)),status="running",actual_parents=n,root=SEED)
    with heartbeat(out,job):
        manifest=out/"manifest.json"
        if manifest.exists() and sim.digest(manifest)!=job["config"]:
            raise ValueError("changed experiment")
        atomic(manifest,encode(cfg))
        engine=Engine(out/"build")
        sim._LIB=engine.lib.rollout
        assert m.plant is sim
        raw=data(n)
        for i in (0,8,16,24):
            episode(engine,raw,i,"M",CUT,"signed4_49")
        outputs=[]
        tags=[]
        for offset in range(0,n*8,CHUNK):
            path=out/f"batch_{offset:04d}.npz"
            done=path.with_suffix(".done")
            tag=dict(config=job["config"],start=offset,exit=0)
            visible=inputs(raw,offset)
            prev=out/"pilot.json"
            if done.exists():
                if not resume or json.loads(done.read_bytes())!=dict(tag,sha=sim.digest(path)):
                    raise ValueError("invalid batch receipt")
                if offset==0 and n==N:
                    check=json.loads(prev.read_bytes())
                    assert check["visible"]==[visible] and check["outputs"]==[sim.digest(path)]
            else:
                t=time.perf_counter()
                arrays=compute(engine,raw,cfg,offset)
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f,**arrays)
                path.with_suffix(".partial").replace(path)
                atomic(done,encode(dict(tag,sha=sim.digest(path))))
                print(offset+32,"of",n*8,"histories",round(time.perf_counter()-t,3),"s",flush=True)
            outputs.append(sim.digest(path))
            tags.append(visible)
            job["last_checkpoint"]=path.name
        name="pilot.json" if n==4 else "frozen.json"
        atomic(out/name,encode(dict(job,status="frozen",visible=tags,outputs=outputs,exit=0)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--parents",type=int,choices=(4,128),default=128)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    if args.parents==128 and not (args.out/"pilot.json").exists():
        cli.error("run --parents 4 with the same output folder first")
    run(args.out,args.parents,args.resume)
