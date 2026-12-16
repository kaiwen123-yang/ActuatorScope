"""Read-only P13HM replay + P14C interventions. No training, GPU or device."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from p13_menu_run import data,SEED
from p13_runtime import B,LEGACY,FLAGS,SOURCE,sim
from p13_data import SelectedPlant,truth49
from study import digest,atomic,encode,heartbeat

PANEL=sim.ROOT/"local/p13/neural/menu/rolling"
SOURCE_CPP=HERE/"p14_cause_core.cpp"
NAMES=["gn","signed","consensus","bridge","anchor","plain","fixed","rnn"]
STAGES=("first","prefix","common")
N=1024
SIZE=32


def library(cache):
    cache.mkdir(exist_ok=True,parents=True)
    files=[SOURCE_CPP,SOURCE,LEGACY,sim.SRC]
    libpath=cache.resolve()/("_".join(sim.digest(p)[:12] for p in files)+".so")
    if not libpath.exists():
        tmp=libpath.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*FLAGS,"-I",str(SOURCE.parent),"-I",str(LEGACY.parent),
                        "-I",str(sim.SRC.parent),str(SOURCE_CPP),"-o",str(tmp)],check=True)
        tmp.replace(libpath)
    lib=ct.CDLL(str(libpath))
    P,I=ct.c_void_p,ct.c_int
    lib.rollout.argtypes=[I]*4+[P]*7
    lib.rollout.restype=None
    sim._LIB=lib.rollout
    lib.cause_run.argtypes=[I]*3+[P]*15
    lib.cause_run.restype=None
    return lib


def archive(folder):
    meta_file=sim.ROOT/"results/p13_roll_receipt.json"
    released=json.loads(meta_file.read_bytes())
    cache=meta_file.with_name("p13_roll_stats.npz")
    assert sim.digest(cache)==released["sha"]
    inputs,markers=[],[]
    for i in range(4):
        src=folder/f"shard_{i}"
        cfg=released["config"]["HM"][i]
        assert cfg["seed"]==5101 and cfg["methods"]==NAMES and cfg["shard"]==i
        assert cfg["source"]["root"]==SEED and cfg["source"]["cut"]==200
        assert json.loads((src/"final.done").read_bytes())==dict(config=cfg,parents=32,exit=0)
        for path in (SOURCE,LEGACY,sim.SRC,HERE.parent/"p13_menu_views.py"):
            if not path.is_file():
                path=sim.ROOT/"tools"/path.name
            assert cfg["source"]["source"][path.name]==sim.digest(path)
        for off in range(i*256,(i+1)*256,SIZE):
            path=src/f"part_{off:04d}.npz"
            key=sim.digest(path)
            assert json.loads(path.with_suffix(".done").read_bytes())==dict(
                config=cfg,begin=off,output=key,exit=0)
            with np.load(path,allow_pickle=False) as z:
                inputs.append({k:z[k] for k in ("actions","ref","rms","y")})
            markers.append(key)
    arrays={k:np.concatenate([a[k] for a in inputs]) for k in inputs[0]}
    with np.load(cache,allow_pickle=False) as z:
        for key in ("actions","rms"):
            np.testing.assert_array_equal(arrays[key],z["HM_"+key])
    assert arrays["actions"].shape==(N,8,12)
    assert 0<=arrays["actions"].min()<=arrays["actions"].max()<49
    return arrays,dict(archive=sim.digest(meta_file),outputs=markers)


def requests(actions,stage):
    n=len(actions)
    command=actions//7
    if stage=="first":
        matrix=np.full_like(command,-1,dtype=np.int8)
        matrix[:,1:,0]=command[:,1:,0]
    elif stage=="prefix":
        matrix=np.full((n,len(NAMES),13,12),-1,np.int8)
        for k in range(1,13):
            matrix[:,:,k,:k]=command[:,:,:k]
    else:
        matrix=np.full((n,12,7,12),-1,np.int8)
        for t in range(12):
            matrix[:,t,:,:t]=command[:,0,None,:t]
            matrix[:,t,:,t]=np.arange(7)
    return matrix.reshape(n,-1,12)


def verify_execution(raw,a,y):
    """Independent replay by time slot, bypassing the shared-prefix evaluator."""
    n,j,_=a.shape
    x=np.repeat(raw["cut"],j,axis=0)
    p=np.repeat(raw["params"],j,axis=0)
    rows=np.arange(n).repeat(j)
    for k,t in enumerate(range(0,200,17)):
        choice=a[:,:,k].reshape(-1)
        plan=raw["plan"][rows,choice,t:t+17]
        gain=raw["gain"][rows,choice]
        q,end,_=sim.simulate(x,p,plan[:,None],gain[:,None])
        np.testing.assert_array_equal(q[:,0],y[:,:,t:t+17].reshape(n*j,-1))
        x=end[:,0]


def run_batch(lib,inputs,known,stage,workers):
    n=len(inputs["parent"])
    acts=known["actions"]
    req=requests(acts,stage)
    q=req.shape[1]
    out=np.empty((n,q,12),dtype=np.int8)
    evaluated=np.empty_like(out)
    track=np.empty((n,q,200))
    nodes=np.zeros(n,np.int32)
    plants=[SelectedPlant(inputs,i) for i in range(n)]
    source=np.stack([p.source for p in plants]).astype(np.int32)
    noise=np.stack([p.noise for p in plants])
    data=[B]+[np.ascontiguousarray(inputs[k],np.float64) for k in
              ("rx","committed","plan","gain","ref","cut","params")]
    assert all(np.isfinite(v).all() for v in data)
    assert source.shape==(n,200) and noise.shape==(n,200,2)
    assert np.all(source<np.arange(200))
    args=data+[source,noise,req,out,evaluated,track,nodes]
    lib.cause_run(n,workers,q,*(a.ctypes.data for a in args))
    assert (nodes>0).all() and np.isfinite(track).all()
    np.testing.assert_array_equal(out,np.where(req<0,evaluated//7,req))
    verify_execution(inputs,out,track)
    cost=1000*np.sqrt(np.mean((track-inputs["ref"][:,None])**2,-1))
    extra={}
    if stage=="first":
        np.testing.assert_array_equal(evaluated[:,0],acts[:,0])
        np.testing.assert_array_equal(track[:,0],known["y"][:,0])
        np.testing.assert_array_equal(track[:,:,:17],known["y"][:,:,:17])
        initial=truth49(inputs)
        np.testing.assert_array_equal(initial[:,::8],inputs["labels"])
        extra["joint"]=1000*np.sqrt(np.mean((initial-inputs["ref"][:,None])**2,-1))
    elif stage=="prefix":
        v=track.reshape(n,8,13,200)
        np.testing.assert_array_equal(v[:,:,12],known["y"])
        np.testing.assert_array_equal(v[:,:,0],np.repeat(known["y"][:,0:1],8,axis=1))
        for t in range(1,13):
            stop=min(200,17*t)
            np.testing.assert_array_equal(v[:,:,t,:stop],known["y"][:,:,:stop])
        cost=cost.reshape(n,8,13)
    else:
        cost=cost.reshape(n,12,7)
        r=track.reshape(n,12,7,200)
        for t in range(12):
            np.testing.assert_array_equal(r[:,t,:,:17*t],
                   np.repeat(known["y"][:,0:1,:17*t],7,axis=1))
            np.testing.assert_array_equal(r[np.arange(n),t,acts[:,0,t]//7],known["y"][:,0])
        extra["best"]=cost.argmin(-1).astype("i1")
    return dict(cost=cost,counts=nodes,executed=out,policy=evaluated,**extra)


def coefficients(raw):
    """Equivalence classes of actual target+gain, not nominal plan indices."""
    result=np.zeros((len(raw["rx"]),12,7),np.int8)
    for i in range(len(result)):
        for k,t in enumerate(range(0,200,17)):
            groups={}
            for j in range(7):
                key=(raw["gain"][i,j],*raw["plan"][i,j,t:t+17])
                result[i,k,j]=groups.setdefault(key,j)
    return result


def execute(cfg):
    if os.getenv("OMP_MAX_ACTIVE_LEVELS","1")!="1":
        raise ValueError("disable nested OpenMP workers")
    out=cfg.out/cfg.stage
    out.mkdir(exist_ok=True,parents=True)
    lib=library(cfg.out/"build")
    old,inputs=archive(cfg.source)
    files=[Path(__file__),SOURCE_CPP,SOURCE,sim.SRC,LEGACY,Path(sys.modules["p13_menu_run"].__file__),
           Path(sys.modules["p13_data"].__file__),Path(sys.modules["p13_runtime"].__file__)]
    manifest=dict(names=NAMES,seed=5101,root=SEED,stage=cfg.stage,cut=200,parents=128,
                  input=inputs,code={p.name:sim.digest(p) for p in files},
                  workers=cfg.workers,python=platform.python_version(),numpy=np.__version__,
                  compiler=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip(),
                  flags=FLAGS,hardware=False,clock="ideal")
    job=dict(config=digest(encode(manifest)),status="running",stage=cfg.stage,finished=0)
    with heartbeat(out,job):
        path=out/"manifest.json"
        if path.exists() and sim.digest(path)!=job["config"]:
            raise ValueError("changed inputs, choose a fresh run directory")
        atomic(path,encode(manifest))
        d=data(128)
        np.testing.assert_array_equal(old["ref"],d["ref"])
        # Revalidate archived responses under the same physical equations.
        verify_execution(d,old["actions"]//7,old["y"])
        d["labels"]=sim.simulate(d["cut"],d["params"],d["plan"],d["gain"])[0]
        target=N if not cfg.pilot else 32
        signals=[]
        costs=[]
        for off in range(0,target,SIZE):
            dest=out/f"part_{off:04d}.npz"
            done=dest.with_suffix(".done")
            s=slice(off,off+SIZE)
            raw={k:v[s] for k,v in d.items()}
            known={k:v[s] for k,v in old.items()}
            info=dict(config=job["config"],begin=off,exit=0)
            if done.exists():
                if not cfg.resume or json.loads(done.read_bytes())!=dict(info,sha=sim.digest(dest)):
                    raise ValueError("changed intervention block")
            else:
                a=time.perf_counter()
                z=run_batch(lib,raw,known,cfg.stage,cfg.workers)
                if cfg.stage=="first":
                    z.update(observed=known["actions"],original=known["rms"],groups=coefficients(raw))
                with dest.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f,**z)
                dest.with_suffix(".partial").replace(dest)
                atomic(done,encode(dict(info,sha=sim.digest(dest))))
                print(cfg.stage,off+SIZE,"of",N,"nodes",int(z["counts"].sum()),
                      "seconds",round(time.perf_counter()-a,3),flush=True)
            signals.append(sim.digest(dest))
            with np.load(dest,allow_pickle=False) as f:
                costs.append(f["cost"])
            job["finished"]=off+SIZE
            job["last_checkpoint"]=dest.name
        full=np.concatenate(costs)
        if cfg.stage=="common" and target==N:
            dest=out/"gn_q.npy"
            with dest.with_suffix(".partial").open("wb") as f:
                np.save(f,full,allow_pickle=False)
            dest.with_suffix(".partial").replace(dest)
            job["gn_q"]=dict(sha=sim.digest(dest),shape=list(full.shape),unit="mrad")
        atomic(out/("pilot.json" if cfg.pilot else "final.json"),
               encode(dict(job,status="complete",outputs=signals,exit=0)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=PANEL)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--stage",choices=STAGES,required=True)
    cli.add_argument("--workers",type=int,choices=(1,2,3,4,5),default=4)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--resume",action="store_true")
    execute(cli.parse_args())
