"""Conditional exchange of availability schedules. Never reuse another policy's sensor trajectory."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_runner import (module,make_engine,source,plant,context,Native,confirm,Register,
                        issue_plan,WORK,ROOT,LOCK,CUT,SEED,TICKS,NAMES,record,locked,now,fam)

CONTROL=("fork","plain","gru")
CASES=["gn"]+[f"{k}_{a}" for k in CONTROL for a in ("observed","gn_slots","model_slots")]


def evaluate(e,d,i,u,log,nets):
    # Allocation logs are exogenous in this diagnostic. Each intervention
    # obtains only the tier for the current issue slot, never future feedback.
    reg=Register(issue_plan(d["rx"][i,:LOCK].copy(),u[LOCK:].copy(),d["plan"][i],d["gain"][i],d["ref"][i]))
    groups=[(list(range(len(CASES))),context(e,d,i,u[CUT:]),plant(d,i,14121652),0,d["rx"][i,CUT:])]
    tr=np.full((len(CASES),12,2),-1,np.int64)
    y=np.full((len(CASES),200),np.nan)
    for k,t in enumerate(TICKS):
        more=[]
        for ids,m,obj,last,rx in groups:
            backup=m.reserve(t,last)
            preview=m.plan()
            m.derivatives()
            gn=m.update(rx)
            actions={"gn":gn}
            split={}
            for j in ids:
                if j==0:
                    model,donor="gn","gn"
                else:
                    key=CONTROL[(j-1)//3]
                    position=(j-1)%3
                    model=key if position<2 else "gn"
                    donor="gn" if position==1 else key
                level=int(log[NAMES.index(donor),k,0])
                if model not in actions:
                    actions[model]=nets[model].live(m)//7
                if level==4:
                    selected=reg.slots[t].index
                else:
                    assert 0<=level<=3
                    selected=(actions[model],gn,preview,backup)[level]
                tr[j,k]=[level,selected]
                split.setdefault(selected,[]).append(j)
            clones=[(m,obj)]+[(m.fork(),obj.fork()) for _ in range(len(split)-1)]
            for (a,policies),(obs,sim) in zip(split.items(),clones):
                packet,segment=sim.step(a)
                y[policies,t:t+len(segment)]=segment
                if k==11:
                    obs.close()
                else:
                    more.append((policies,obs,sim,a,packet))
        groups=more
    same=[0,1,4,7]
    ids=[NAMES.index(s) for s in ("gn",*CONTROL)]
    np.testing.assert_array_equal(tr[same,:,1],log[ids,:,1])
    return tr,y


def extract(version,backend):
    dirname=WORK if backend=="stock" else WORK/"vector"
    folder=dirname/"runs"/version/"paced"
    dest=WORK/"cross"/f"{version}_{backend}"
    with locked(dest):
        lib=module()
        e=make_engine(lib)
        nets={key:Native(lib,key,SEED,WORK/("models" if version=="approx" else "exact")) for key in CONTROL}
        cfg=dict(version=version,backend=backend,code=fam.digest(Path(__file__)),
                 weights={k:n.sha for k,n in nets.items()},hardware=False)
        for first in range(0,32,4):
            part=f"part_{first:04d}.npz"
            path=folder/part
            marker=json.loads(path.with_suffix(".done").read_text())
            assert marker["exit"]==0 and marker["sha"]==fam.digest(path)
            assert all(marker["config"]["networks"][k]==n.sha for k,n in nets.items())
            token=dict(config=cfg,first=first,source=marker["sha"],exit=0)
            out=dest/part
            done=out.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(token,sha=fam.digest(out))
                continue
            record(dest/"heartbeat.json",dict(first=first,updated=now()))
            d,u=source("eval",first,4)
            with np.load(path,allow_pickle=False) as f:
                log=f["trace"]
                assert log[:,:, :,0].min()>=0 and log[:,:,:,0].max()<=4
                results=[evaluate(e,d,i,u[i],log[i],nets) for i in range(32)]
                tr,y=map(np.stack,zip(*results))
                confirm(d,tr,y)
                np.testing.assert_array_equal(y[:,[0,1,4,7]],f["y"][:,[0,2,3,4]])
            cost=np.sqrt(((y-d["ref"][:,None])**2).mean(-1))*1000
            np.savez(out,cost=cost,action=tr[:,:,:,1].astype(np.int8))
            record(done,dict(token,sha=fam.digest(out)))
            print(version,backend,first+4,flush=True)
        record(dest/"final.done",dict(config=cfg,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version",choices=("approx","exact"))
    cli.add_argument("backend",choices=("stock","vector"))
    a=cli.parse_args()
    extract(a.version,a.backend)
