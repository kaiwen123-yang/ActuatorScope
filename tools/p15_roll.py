"""Ideal-clock policy interventions. Only the selected physical path reveals packets."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from p15_data import WORK,ROOT,OUT,now,record,locked,raw,SPLITS,engine,Observer,CUT,FEATURES,fam
from p13_data import SelectedPlant

PANEL="repeat"
N=32
SHARDS=4
TICKS=tuple(range(0,200,17))
ROOT_SEED=SPLITS[PANEL][0]
MODELS=[f"{version}_{size}_{kind}_5101" for version in ("base","long","more","tuned")
        for size in ("1440k","14400k")
        for kind in (("robust","plain","gru") if version=="tuned" else ("fork","plain","gru"))]
NAMES=["gn4","signed",*MODELS]
FOLDER=WORK/"rolling"


def freeze():
    lock=WORK/"evaluation.lock"
    s=json.loads(lock.read_text())
    assert s["source"]["p15_roll.py"]==fam.digest(Path(__file__))
    return dict(plan=fam.digest(lock),models=NAMES,root=ROOT_SEED,parents=N,
                seed=5101,cut=200,timed=False,hardware=False)


def data():
    cfg=freeze()
    with locked(FOLDER):
        file=FOLDER/"plant.npz"
        meta=FOLDER/"plant.done"
        if meta.is_file():
            assert json.loads(meta.read_text())==dict(config=cfg,sha=fam.digest(file),exit=0)
            return
        e=engine()
        d,pre=raw(PANEL,0,N)
        fields=("rx","plan","gain","ref","params","cut","parent")
        np.savez(file,**{k:d[k] for k in fields},committed=pre)
        record(meta,dict(config=cfg,sha=fam.digest(file),exit=0))


def plant(d,i):
    obj=SelectedPlant(d,i)
    rng=np.random.default_rng([ROOT_SEED,2,int(d["parent"][i]),i%8//2])
    obj.source=np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200))
    obj.stale=np.diff(obj.source,prepend=-1)==0
    obj.stale[:3]=True
    obj.stale[3]=False
    obj.noise=rng.normal(0.,.15,(200,2))
    return obj


def check(d,first,a,y):
    # Fully independent reintegration using actual action history; no observer.
    b,m,k=a.shape
    idx=np.repeat(np.arange(first,first+b),m)
    params=d["params"][idx]
    z=d["cut"][idx]
    assert k==12 and a.min()>=0 and a.max()<7
    for j,t in enumerate(TICKS):
        action=a[:,:,j].ravel()
        v,z1,_=fam.simulate(z,params,d["plan"][idx,action,None,t:t+17],d["gain"][idx,action,None])
        np.testing.assert_array_equal(v[:,0],y.reshape(b*m,200)[:,t:t+17])
        z=z1[:,0]


def batch(e,d,first,nets):
    import torch
    from fork.p15_world import inputs
    # Use the same evaluation precision as the once-only forecasts.
    b,m=32,len(NAMES)
    graph=[]
    for i in range(first,first+b):
        obs=Observer(e,d["rx"][i,:CUT],d["plan"][i],d["gain"][i],d["ref"][i],
                     d["committed"][i],cut=CUT)
        graph.append((i,list(range(m)),obs,plant(d,i),0,d["rx"][i,200:],d["rx"][i]))
    y=np.full((b,m,200),np.nan)
    a=np.full((b,m,12),-1,np.int8)
    pairs=np.full_like(a,-1)
    local_gn=np.full_like(a,-1)
    nodes=[]
    for k,t in enumerate(TICKS):
        nodes.append(len(graph))
        # Observers with the same physical prefix can be evaluated just once.
        features=[]
        owners=np.empty((m,b),dtype=np.int32)
        for h,(i,ids,obs,obj,last,packet,history) in enumerate(graph):
            obs.prepare(t,last)
            obs.update(packet)
            f=obs.features()
            datum={key:f[key].astype("f") for key in FEATURES}
            datum["rx"]=history.astype("f")
            features.append(datum)
            owners[ids,i-first]=h
            local_gn[i-first,ids,k]=int(obs.indices[1])//7
        rawx={key:torch.as_tensor(np.stack([v[key] for v in features]),device="cuda") for key in features[0]}
        x=inputs(rawx)
        for name in ("ev","info","influence"):
            x[name]=x[name].half().float()
        ref=torch.as_tensor((1000.*d["ref"][first:first+b][:,np.minimum(199,t+np.arange(200))]).astype("f"),
                            device="cuda").double()
        actions=[]
        owners_t=torch.tensor(owners,dtype=torch.long,device="cuda")
        for j,net in enumerate(nets,2):
            part={u:v.index_select(0,owners_t[j]) for u,v in x.items()}
            traj,_,_,_,weight=net(part)
            prices=(((traj.double()-ref[:,None,None]).square().mean(-1)).sqrt()*weight[:,:,None].double()).sum(1)
            actions.append(prices.argmin(1))
        pairs[:,2:,k]=torch.stack(actions,1).cpu().numpy()
        follow=[]
        for i,ids,obs,obj,last,packet,history in graph:
            groups={}
            for controller in ids:
                if controller<2:
                    pairs[i-first,controller,k]=obs.indices[controller+1]
                selected=int(pairs[i-first,controller,k])//7
                groups.setdefault(selected,[]).append(controller)
            copies=[(obs,obj)]+[(obs.fork(),obj.fork()) for _ in range(len(groups)-1)]
            for (chosen,active),(model,p) in zip(groups.items(),copies):
                received,segment=p.step(chosen)
                y[i-first,active,t:t+len(segment)]=segment
                a[i-first,active,k]=chosen
                if k==11:
                    model.close()
                else:
                    hx=np.concatenate((history[17:],received))
                    assert hx.shape==(240,8)
                    follow.append((i,active,model,p,chosen,received,hx))
        graph=follow
    np.testing.assert_array_equal(a,pairs//7)
    check(d,first,a,y)
    assert np.isfinite(y).all()
    return dict(y=y,actions=a,pairs=pairs,local_gn=local_gn,ref=d["ref"][first:first+b],nodes=np.array(nodes))


def run(shard,pilot=False):
    import torch
    from p15_collection import restore,members
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=freeze()
    p=FOLDER/"plant.npz"
    assert json.loads(p.with_suffix(".done").read_text())==dict(config=cfg,sha=fam.digest(p),exit=0)
    with np.load(p,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    e=engine()
    folder=FOLDER/f"worker_{shard}"
    lock=json.loads((WORK/"evaluation.lock").read_text())
    with locked(folder),torch.inference_mode():
        nets=[]
        for key in MODELS:
            net,info=restore(members()[key])
            assert info["checkpoint"]==lock["models"][key]["checkpoint"]
            nets.append(net)
        for first in range(shard*32,N*8,32*SHARDS):
            path=FOLDER/f"batch_{first:04d}.npz"
            done=path.with_suffix(".done")
            tag=dict(config=cfg,begin=first,exit=0)
            if done.is_file():
                assert json.loads(done.read_text())==dict(tag,sha=fam.digest(path))
            else:
                record(folder/"heartbeat.json",dict(time=now(),first=first))
                start=time.monotonic()
                result=batch(e,d,first,nets)
                np.savez(path,**result)
                record(done,dict(tag,sha=fam.digest(path)))
                print(shard,first+32,"of",N*8,"seconds",round(time.monotonic()-start,2),
                      "prefixes",result["nodes"].tolist(),flush=True)
            if pilot:
                break
        record(folder/("pilot.done" if pilot else "final.done"),dict(config=cfg,shard=shard,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("data","run"))
    cli.add_argument("--shard",type=int,choices=range(SHARDS),default=0)
    cli.add_argument("--pilot",action="store_true")
    a=cli.parse_args()
    if a.action=="data":
        data()
    else:
        run(a.shard,a.pilot)
