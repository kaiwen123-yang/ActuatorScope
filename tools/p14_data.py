"""Train on GN4's realized input distribution. Privileged state enters scoring only."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic
from unittest.mock import patch
import numpy as np
from p13_views import ROOT,Engine,Observer,CUT,signature,fam
from p13_data import SelectedPlant
from p13_runtime import FLAGS,SOURCE
from p11_dag import record,locked,now
import p13_menu_views as mv

WORK=ROOT/"local/p14"
OUT=ROOT/"results"
CPP=SOURCE.with_name("p14_inputs.cpp")
TICKS=tuple(range(0,200,17))
SPLITS={"train":(13121631,512),"cal":(14121651,128),"eval":(14121652,128),"hm":(13121652,128)}
WIDTH=12*24+7*24+12*7


def code():
    return {**signature(),**{p.name:fam.digest(p) for p in (
           Path(__file__),CPP,Path(mv.__file__),ROOT/"tools/p13_contact_menu.py",
           ROOT/"tools/p13_contact_precision.py",ROOT/"tools/p13_contact.py")}}


def pack(split,first,count):
    root,n=SPLITS[split]
    assert 0<=first and first+count<=n and first%4==count%4==0
    name="dev" if split=="train" else "repeat"
    with patch.dict(mv.SPLITS,{name:(root,n)}):
        d,commit=mv.pack(first,count,name)
    assert (d["rx"][:,3:,3]>=.001).all() and (d["rx"][:,3:,3]<=.003).all()
    assert not ((d["params"][:,8]==2)&(d["params"][:,9]==1)).any()
    return d,commit


def compile_module(source,extra=()):
    folder=WORK/"build"
    folder.mkdir(exist_ok=True,parents=True)
    paths=(source,CPP,SOURCE,SOURCE.with_name("p12_core.cpp"),fam.SRC,*extra)
    stem=hashlib.sha256("".join(fam.digest(p) for p in paths).encode()).hexdigest()[:18]
    file=folder/(source.stem+"_"+stem+".so")
    if not file.is_file():
        tmp=file.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*FLAGS,"-I",str(ROOT/"tools"),str(source),"-o",str(tmp)],check=True)
        tmp.replace(file)
    return ct.CDLL(str(file))


def engine():
    device=Engine(WORK/"build")
    fam._LIB=device.lib.rollout
    module=compile_module(CPP)
    module.p14_inputs.argtypes=[ct.c_void_p]*4
    module.p14_inputs.restype=ct.c_int
    module.p14_finite.argtypes=[ct.c_void_p]
    module.p14_finite.restype=ct.c_int
    device.mapping=module
    return device


def context(e,d,i,commit):
    return Observer(e,d["rx"][i,:CUT],d["plan"][i],d["gain"][i],d["ref"][i],commit,CUT,
                    signed=False,events=False)


def encode(m):
    assert m.ready and m.ptr and not m.signed and m.modes==4
    x=np.empty(WIDTH,np.float32)
    b=np.empty(7)
    pair=np.empty(7,np.int32)
    a=m.engine.mapping.p14_inputs(m.ptr,x.ctypes.data,b.ctypes.data,pair.ctypes.data)
    assert a==m.pair//7 and pair[a]==m.pair
    return x,b,pair


def observe(e,d,i,commit):
    # Only the selected plant carries hidden state; the encoder receives no such state.
    plant=SelectedPlant(d,i)
    last,rx=0,d["rx"][i,CUT:]
    obs=[]
    with context(e,d,i,commit) as model:
        for t in TICKS:
            model.prepare(t,last)
            last=model.update(rx)
            x,b,p=encode(model)
            state=plant.x[0].copy()
            rx,y=plant.step(last)
            obs.append((x,b,p,state,last,y))
    x,b,p,z,actions,y=zip(*obs)
    return np.stack(x),np.stack(b),np.stack(p),np.stack(z),np.asarray(actions),np.concatenate(y)


def labels(d,states,actions,y,pair):
    # Replace one prefix choice at an actual GN4 boundary, then replay the same
    # subsequent action INDICES. The low-level commands use branch-specific feedback.
    n=len(y)
    idx=np.arange(n)
    ref=d["ref"]
    sq=(1000*(y-ref))**2
    greedy=np.sqrt(sq.mean(1))
    follow,hold=[],[]
    for k,t in enumerate(TICKS):
        seg=slice(t,t+17)
        a,z,_=fam.simulate(states[:,k],d["params"],d["plan"][:,:,seg],d["gain"])
        np.testing.assert_array_equal(a[idx,actions[:,k]],y[:,seg])
        total=sq[:,:t].sum(1,keepdims=True)+((1000*(a-ref[:,None,seg]))**2).sum(-1)
        fixed=total.copy()
        if k<11:
            h=np.repeat(idx,7)
            tail=(pair[:,k].reshape(-1)%7)
            r,_,_=fam.simulate(z.reshape(-1,19),d["params"][h],
                d["plan"][h,tail,None,t+17:],d["gain"][h,tail,None])
            fixed+=((1000*(r.reshape(n,7,-1)-ref[:,None,t+17:]))**2).sum(-1)
            for l in range(k+1,12):
                sl=slice(17*l,17*l+17)
                chosen=actions[h,l]
                path,z,_=fam.simulate(z.reshape(-1,19),d["params"][h],
                    d["plan"][h,chosen,None,sl],d["gain"][h,chosen,None])
                total+=((1000*(path.reshape(n,7,-1)-ref[:,None,sl]))**2).sum(-1)
        follow.append(np.sqrt(total/200))
        hold.append(np.sqrt(fixed/200))
    future,open_loop=map(lambda v:np.stack(v,1),(follow,hold))
    np.testing.assert_allclose(np.take_along_axis(future,actions[:,:,None],2)[:,:,0],
        np.broadcast_to(greedy[:,None],actions.shape),rtol=1.e-12,atol=1.e-12)
    np.testing.assert_array_equal(future[:,-1],open_loop[:,-1])
    return future,open_loop,greedy


def build(e,split,first):
    d,commit=pack(split,first,4)
    arrays=[observe(e,d,i,u) for i,u in enumerate(commit)]
    x,b,p,z,act,y=map(np.stack,zip(*arrays))
    assert (act==b.argmin(2)).all() and (p//7==np.arange(7)).all()
    future,fixed,rms=labels(d,z,act,y,p)
    assert all(np.isfinite(v).all() for v in (x,b,future,fixed))
    return dict(features=x,bill=b,pair=p.astype(np.uint8),action=act.astype(np.uint8),
                follow=future,fixed=fixed,rms=rms)


def config(split):
    root,n=SPLITS[split]
    return dict(code=code(),root=root,parents=n,cut=CUT,split=split,hardware=False)


def collect(split,shard,parts,pilot):
    e=engine()
    cfg=config(split)
    folder=WORK/"data"/split
    folder.mkdir(parents=True,exist_ok=True)
    n=cfg["parents"]
    assert 0<=shard<parts and n%(4*parts)==0
    with locked(folder/f"worker_{shard}"):
        for first in range(n*shard//parts,n*(shard+1)//parts,4):
            dest=folder/f"part_{first:04d}.npz"
            marker=dest.with_suffix(".done")
            check=dict(config=cfg,begin=first,exit=0)
            if marker.is_file():
                assert json.loads(marker.read_text())==dict(check,sha=fam.digest(dest))
            else:
                record(folder/f"worker_{shard}/heartbeat.json",dict(begin=first,updated=now()))
                begin=monotonic()
                output=build(e,split,first)
                with dest.with_suffix(".tmp").open("wb") as fp:
                    np.savez(fp,**output)
                dest.with_suffix(".tmp").replace(dest)
                record(marker,dict(check,sha=fam.digest(dest)))
                print(split,first+4,"seconds",round(monotonic()-begin,2),"rms",output["rms"].mean(),flush=True)
            if pilot:
                break
        record(folder/f"worker_{shard}"/("pilot.done" if pilot else "final.done"),
               dict(config=cfg,shard=shard,parts=parts,exit=0))


def read(split):
    cfg=config(split)
    folder=WORK/"data"/split
    rows=[]
    for i in range(0,cfg["parents"],4):
        p=folder/f"part_{i:04d}.npz"
        assert json.loads(p.with_suffix(".done").read_text())==dict(
                config=cfg,begin=i,exit=0,sha=fam.digest(p))
        with np.load(p,allow_pickle=False) as f:
            rows.append({k:f[k] for k in f.files})
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=list(SPLITS))
    cli.add_argument("shard",type=int)
    cli.add_argument("parts",type=int)
    cli.add_argument("--pilot",action="store_true")
    opt=cli.parse_args()
    collect(opt.split,opt.shard,opt.parts,opt.pilot)
