"""P15 world-model fixtures. Use a CPU process for generation. No devices."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
from p13_views import Engine, Observer, ROOT, fam, signature, CUT
from p11_dag import record, locked, now

WORK=ROOT/"local/p15"
OUT=ROOT/"results"
SPLITS={"train":(15121901,1024),"dev":(15121902,128),"repeat":(15121903,256),"shift":(15121904,128)}
BLOCK=8
FEATURES=("params","state","A","innovation","B","base","score","weight","events","signed")
TARGETS=("state_y","params_y","truth","future_y")
FILES=("p13_menu_views.py","p13_contact_menu.py","p13_contact_precision.py","p13_contact.py",
       "p12_gate.py","p15_data.py")


def config(split):
    root,n=SPLITS[split]
    return dict(split=split,root=root,parents=n,block=BLOCK,hardware=False,cut=CUT,
                code={**signature(),**{k:fam.digest(ROOT/"tools"/k) for k in FILES}})


def engine():
    e=Engine(WORK/"build")
    fam._LIB=e.lib.rollout
    return e


def raw(split,first,n):
    # The existing CPU-only generator imports JAX and masks GPU visibility.
    import p13_menu_views as mv
    root,count=SPLITS[split]
    assert first%4==n%4==0 and 0<=first and first+n<=count
    with patch.dict(mv.SPLITS,{"repeat":(root,count)}):
        if split!="shift":
            d,committed=mv.pack(first,n,"repeat")
        else:
            import p13_contact_menu as menu
            orig=menu.hp.independent_design
            def changed(pid,seed):
                design=orig(pid,seed)
                design[1][:,4]*=1.30
                design[1][:,15]*=1.25
                return design
            # Perturb before history integration. Never swap parameters at the cut.
            with patch.object(menu.hp,"independent_design",changed):
                d,committed=mv.pack(first,n,"repeat")
    assert not np.any((d["params"][:,8]==2)&(d["params"][:,9]==1))
    assert ((d["rx"][:,3:,3]>=.001)&(d["rx"][:,3:,3]<=.003)).all()
    np.testing.assert_array_equal(d["rx"][:,CUT:,0],committed)
    return d,committed


def observe(e,rx,plan,gain,ref,committed):
    # No hidden states or future packets in the observer's argument list.
    with Observer(e,rx[:CUT],plan,gain,ref,committed,cut=CUT) as m:
        m.prepare(0,0)
        m.update(rx[CUT:])
        a=m.features()
        # A BLAS reduction can round ties differently. Retain the native
        # FP64 decision and verify its cost, including the strict summation order.
        for field,pick in (("cost",m.pair),("raw_cost",m.indices[1])):
            price=sum(a["weight"][k]*a[field][k] for k in range(4))
            assert price.argmin()==pick
            vector=a["weight"]@a[field]
            assert vector[pick]-vector.min()<1.e-9
        assert not np.any(a["innovation"][:,a["rx"][:,4]!=0])
        result={k:a[k].astype("f") for k in FEATURES}
        result["physical"]=np.array([m.indices[1],m.pair,a["raw_cost"][0].argmin()],dtype="u1")
        return result


def simulate_labels(d):
    x,p,u,g=(d[k] for k in ("cut","params","plan","gain"))
    n=len(p)
    y,s,trace=fam.simulate(x,p,u[:,:,:17],g,True)
    w,_,tail=fam.simulate(s.reshape(-1,19),p.repeat(7,0),u[:,:,17:].repeat(7,0),g.repeat(7,0),True)
    full=np.concatenate((y.repeat(7,1),w.reshape(n,49,183)),2)
    tap=np.concatenate((trace.repeat(7,1),tail.reshape(n,49,183,9)),2)
    # Public controller uses the same plant equations, but different fitted states.
    diag=fam.simulate(x,p,u,g)[0]
    np.testing.assert_array_equal(full[:,::8],diag)
    branches=full.reshape(n,7,7,200)
    assert (branches[:,:,:,:18]==branches[:,:,:1,:18]).all()
    # Strict causal horizon: prediction at sample k uses branch data through k only.
    cols=tap[:,:,::10,:][:,:,:,[0,1,5,6,8]]
    return dict(state_y=x.astype("f"),params_y=p.astype("f"),truth=(1000*full).astype("f"),
                future_y=cols.astype("f"))


def build(e,split,first):
    d,u=raw(split,first,BLOCK)
    records=[observe(e,*(d[k][i] for k in ("rx","plan","gain","ref")),u[i]) for i in range(len(u))]
    parts={k:np.stack([row[k] for row in records]) for k in records[0]}
    parts["rx"]=d["rx"].astype("f")
    parts["ref"]=(d["ref"]*1000).astype("f")
    # Targets are created after the inputs have been frozen.
    parts.update(simulate_labels(d))
    assert all(np.isfinite(v).all() for v in parts.values())
    return parts


def block(split,first):
    return WORK/"data"/split/f"part_{first:04d}.npz"


def read(split,pilot=False):
    cfg=config(split)
    count=BLOCK if pilot else cfg["parents"]
    for i in range(0,count,BLOCK):
        path=block(split,i)
        receipt=json.loads(path.with_suffix(".done").read_text())
        assert receipt==dict(config=cfg,first=i,sha=fam.digest(path),exit=0)
        with np.load(path,allow_pickle=False) as x:
            yield {k:x[k] for k in x.files}


def run(split,worker,workers,pilot):
    if split in ("repeat","shift"):
        assert (WORK/"evaluation.lock").is_file(), "freeze the trained collection first"
    e=engine()
    cfg=config(split)
    n=cfg["parents"]
    assert 0<=worker<workers and n%(BLOCK*workers)==0
    folder=WORK/"data"/split
    owner=folder/f"worker_{worker}"
    with locked(owner):
        for first in range(worker*BLOCK,n,BLOCK*workers):
            path=block(split,first)
            done=path.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(config=cfg,first=first,sha=fam.digest(path),exit=0)
            else:
                record(owner/"heartbeat.json",dict(first=first,time=now()))
                start=time.monotonic()
                data=build(e,split,first)
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez(f,**data)
                path.with_suffix(".tmp").replace(path)
                record(done,dict(config=cfg,first=first,sha=fam.digest(path),exit=0))
                print(split,first,round(time.monotonic()-start,2),"s",path.stat().st_size,flush=True)
            if pilot:
                break
        record(owner/("pilot.done" if pilot else "final.done"),
               dict(config=cfg,worker=worker,workers=workers,exit=0))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("split",choices=SPLITS)
    a.add_argument("worker",type=int)
    a.add_argument("workers",type=int)
    a.add_argument("--pilot",action="store_true")
    run(**vars(a.parse_args()))
