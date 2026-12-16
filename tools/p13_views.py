"""Materialize P13C's actual four-world 49-plan inputs for same-head training."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import p11_family as fam
from p11_dag import record,locked,now

ROOT = fam.ROOT
WORK = ROOT/"local/p13/neural"
sys.path.insert(0,str(ROOT/"tools/deploy"))
from p13_runtime import Engine,Observer,SOURCE,LEGACY,packets
from p13_data import truth49

CUT = 200
FIELDS = ("A","B","weight","innovation","base","signed","rx","score","events")


def signature():
    return {p.name:fam.digest(p) for p in (SOURCE,LEGACY,fam.SRC,Path(__file__),
            SOURCE.with_name("p13_runtime.py"),SOURCE.with_name("p13_data.py"),
            ROOT/"tools/p11_physics.py",ROOT/"tools/p11_family.py")}


def single(engine,history,plan,gain,ref,commit):
    with Observer(engine,history[:CUT],plan,gain,ref,commit,cut=CUT) as obs:
        obs.prepare(0,0)
        obs.update(history[CUT:])
        f = obs.features()
        assert np.isfinite(f["cost"]).all() and f["base"].shape==(4,49,200)
        corrected = f["base"]+f["signed"].repeat(10,axis=-1)
        np.testing.assert_allclose(np.sqrt(((corrected-ref[None,None]*1000)**2).mean(-1)),
                                   f["cost"],rtol=1e-7,atol=2.e-7)
        assert np.allclose(f["signed"][:,0],0.)
        return {k:f[k].astype("f") for k in FIELDS}


def visible(split):
    # Only exogenous schedules and received history can enter the observer.
    d = fam.load(split)
    first = 0 if split=="train" else 512
    pre = np.concatenate([fam.design(i)[0] for i in range(first,first+len(d["plan"])//8)])
    np.testing.assert_array_equal(pre,d["rx"][:,:,0])
    return d,pre[:,CUT:]


def collect(split,count=None):
    # Labels are generated separately. Verify ordering against every P11D diagonal.
    x,scheduled = visible(split)
    private = fam.load(split,True)
    engine = Engine(WORK/"build")
    fam._LIB = engine.lib.rollout
    folder = WORK/split
    n = len(x["rx"]) if count is None else count
    sig = dict(source=signature(),input=fam.digest(fam.WORK/f"{split}.npz"),cut=CUT)
    with locked(folder):
        for i in range(0,n,64):
            path = folder/f"part_{i:04d}.npz"
            done = path.with_suffix(".done")
            if done.is_file():
                assert json.loads(done.read_text())==dict(config=sig,output=fam.digest(path),begin=i,exit=0)
                continue
            record(folder/"heartbeat.json",dict(begin=i,updated=now(),device=False))
            tmp = []
            t = time.monotonic()
            for k in range(i,i+64):
                args = [x[f][k] for f in ("rx","plan","gain","ref")]
                tmp.append(single(engine,*args,scheduled[k]))
            block = {k:np.stack([a[k] for a in tmp]) for k in FIELDS}
            sl = slice(i,i+64)
            block["ref"] = (1000*x["ref"][sl]).astype("f")
            y = truth49({k:private[k][sl] for k in ("cut","params","plan","gain")})
            np.testing.assert_array_equal(y[:,::8],private["labels"][sl])
            branch = y.reshape(64,7,7,200)
            assert (branch[:,:,:,:18]==branch[:,:,:1,:18]).all()
            block["truth"] = (1000*y).astype("f")
            assert all(np.isfinite(a).all() for a in block.values())
            with path.with_suffix(".tmp").open("wb") as handle:
                np.savez(handle,**block)
            path.with_suffix(".tmp").replace(path)
            record(done,dict(config=sig,output=fam.digest(path),begin=i,exit=0))
            print(split,i+64,round(time.monotonic()-t,2),flush=True)
        record(folder/("pilot.done" if count else "final.done"),
               dict(config=sig,count=n,parents=n//8,exit=0))


def read(split,pilot=False):
    folder = WORK/split
    marker = json.loads((folder/("pilot.done" if pilot else "final.done")).read_text())
    assert marker["config"]["source"]==signature() and marker["exit"]==0 and marker["config"]["cut"]==CUT
    assert marker["config"]["input"]==fam.digest(fam.WORK/f"{split}.npz")
    assert marker["count"]==(64 if pilot else dict(train=4096,validation=1024)[split])
    for i in range(0,marker["count"],64):
        path = folder/f"part_{i:04d}.npz"
        assert json.loads(path.with_suffix(".done").read_text())==dict(config=marker["config"],
                    output=fam.digest(path),begin=i,exit=0)
        with np.load(path,allow_pickle=False) as f:
            yield {k:f[k] for k in f.files}


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split",choices=("train","validation"))
    cli.add_argument("--pilot",action="store_true")
    a = cli.parse_args()
    collect(a.split,64 if a.pilot else None)
