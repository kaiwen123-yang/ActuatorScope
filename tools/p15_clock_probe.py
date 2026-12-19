"""Drive-clock diagnosis. Fixed encoders, linear decoders and re-estimated physical branches.
Only the frozen training stage receives true clock labels. No scoring inputs to inference.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from p15_data import WORK,ROOT,OUT,fam,record,locked,now,engine,Observer,CUT
from p13_data import truth49

DIR=WORK/"probe"
SEL=(7,10,11,12)
BINS=((1.,2.,3.,4.),(.22,.45,1.),(5.,12.,1.e4),(1250.,5000.,1.e8))
KEYS=[f"{size}_{k}_5101" for size in ("1440k","14400k") for k in ("fork","plain","gru")]
READERS=("bank","raw",*KEYS)
ROOTS={"new":15121909,"load":15121910}
N=128


def categories(p):
    return np.stack([np.argmin(abs(p[...,k,None]-np.array(q)),axis=-1) for k,q in zip(SEL,BINS)],axis=-1)


def as_labels(c):
    return np.concatenate([np.eye(len(q))[c[...,i]] for i,q in enumerate(BINS)],-1)


def decode(scores):
    parts=np.split(scores,[4,7,10],-1)
    return np.stack([v.argmax(-1) for v in parts],-1)


def design(x,nets):
    import torch
    from fork.p15_world import inputs
    def tw(k):return torch.as_tensor(x[k],device="cuda")
    # Only observational features and the estimated mechanism posterior.
    physics=as_labels(categories(x["params"]))
    bank=(physics*x["weight"][...,None]).sum(1)
    basic=np.concatenate((bank,physics.reshape(len(bank),-1),x["weight"],np.log1p(x["score"])),1)
    raw=tw("rx")
    valid=(raw[...,4]==0)&(raw[...,3]>=0)
    seen=torch.where(valid[...,None],raw,0.)
    seq=torch.stack((raw[...,0]*3,seen[...,1]*4,seen[...,2]/12,seen[...,5]/5,
              seen[...,3]*250,valid.float(),seen[...,6]*2000,seen[...,7]),-1)
    blocks=seq.reshape(len(bank),24,10,8).mean(2).detach().cpu().numpy().reshape(len(bank),-1)
    result={"bank":basic,"raw":np.concatenate((basic,blocks),1)}
    for k,net in nets.items():
        h=net.input(seq.reshape(len(bank),24,80))+net.position
        h=net.compress(net.blocks(h)[0]) if net.kind=="gru" else net.blocks(h)
        h=net.memory(h)
        # Four time windows (early, middle, late and current), fixed across encoders.
        z=h.reshape(len(bank),4,6,48).mean(2).flatten(1).cpu().numpy()
        result[k]=np.concatenate((basic,z),1)
    return result


def load_models():
    import torch
    from p15_eval import restore,EXTRA
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    locked_models=json.loads((OUT/"p15_model_receipt.json").read_text())["models"]
    nets={}
    for key in KEYS:
        net,m=restore(EXTRA/key)
        assert m==locked_models["long_"+key]
        nets[key]=net
    return nets


def fit():
    import torch
    from p15_data import read
    nets=load_models()
    with locked(DIR),torch.inference_mode():
        features=[];y=[]
        for d in read("train"):
            features.append(design({k:d[k] for k in ("params","weight","score","rx")},nets))
            y.append(as_labels(categories(d["params_y"])))
        truth=np.concatenate(y)
        coeffs={}
        for key in READERS:
            x=np.concatenate([f[key] for f in features])
            assert len(x)==8192
            mu=x.mean(0)
            sd=x.std(0).clip(.01)
            z=(x-mu)/sd
            coef=np.linalg.solve(z.T@z+100.*np.eye(z.shape[1]),z.T@(truth-truth.mean(0)))
            coeffs[key]=np.vstack((mu,sd,coef.T))
        coeffs["constant"]=truth.mean(0)
        file=DIR/"fit.npz"
        np.savez(file,**coeffs)
        cfg=dict(sha=fam.digest(file),code=fam.digest(Path(__file__)),roots=ROOTS,
             weights=fam.digest(OUT/"p15_model_receipt.json"),ridge=100,training=1024,
             parents=N,hardware=False)
        path=DIR/"frozen.json"
        if path.exists():
            assert json.loads(path.read_text())==cfg
        else:
            record(path,cfg)
        print("frozen before new parents",fam.digest(path),flush=True)


def confirm():
    cfg=json.loads((DIR/"frozen.json").read_text())
    assert cfg["sha"]==fam.digest(DIR/"fit.npz") and cfg["code"]==fam.digest(Path(__file__))
    return cfg


def generate(panel):
    from unittest.mock import patch
    import p15_data as d
    cfg=confirm()
    folder=DIR/panel
    with locked(folder),patch.dict(d.SPLITS,{"repeat":(ROOTS[panel],N),"shift":(ROOTS[panel],N)}):
        e=engine()
        for i in range(0,N,8):
            ready=folder/f"bank_{i}.done"
            path=ready.with_suffix(".npz")
            if ready.exists():
                assert json.loads(ready.read_text())==dict(config=cfg,part=i,sha=fam.digest(path),exit=0)
                continue
            record(folder/"heartbeat.json",dict(first=i,time=now()))
            data,orders=d.raw("shift" if panel=="load" else "repeat",i,8)
            initial=[]
            for j,u in enumerate(orders):
                with Observer(e,data["rx"][j,:CUT],data["plan"][j],data["gain"][j],
                          data["ref"][j],u,cut=CUT,signed=False,events=False) as m:
                    m.prepare(0,0)
                    m.update(data["rx"][j,CUT:])
                    f=m.features()
                    initial.append((f["params"],f["weight"],f["score"],m.indices[1]))
            params,weights,scores,gn=map(np.stack,zip(*initial))
            truth=truth49(data)
            actual=np.sqrt(((truth-data["ref"][:,None])**2).mean(2))*1000
            np.savez(path,params=params,weight=weights,score=scores,rx=data["rx"],ref=data["ref"],
                     plan=data["plan"],gain=data["gain"],gn=gn,actual=actual,labels=categories(data["params"]))
            record(ready,dict(config=cfg,part=i,sha=fam.digest(path),exit=0))
            print(panel,i+8,flush=True)
        record(folder/"generated.json",dict(panel=panel,exit=0))


def predict(panel):
    import torch
    cfg=confirm()
    nets=load_models()
    directory=DIR/panel
    assert json.loads((directory/"generated.json").read_text())==dict(panel=panel,exit=0)
    with np.load(DIR/"fit.npz") as f:
        coef={k:f[k] for k in f.files}
    with torch.inference_mode():
        predictions=[]
        for i in range(0,N,8):
            path=directory/f"bank_{i}.npz"
            assert json.loads(path.with_suffix(".done").read_text())==dict(config=cfg,part=i,sha=fam.digest(path),exit=0)
            with np.load(path) as d:
                visible={k:d[k].astype("f") for k in ("params","weight","score","rx")}
            features=design(visible,nets)
            proposals=[]
            for k in READERS:
                C=coef[k]
                proposals.append(decode((features[k]-C[0])/C[1]@C[2:].T+coef["constant"]))
            predictions.append(np.stack(proposals,1))
        dest=directory/"proposal.npy"
        np.save(dest,np.concatenate(predictions))
        record(directory/"proposal.done",dict(sha=fam.digest(dest),exit=0))


def realize(x,p):
    # x is the sole received input. Bounds and laws do not depend on true labels.
    u=x["rx"][:,:,0].repeat(4,0)
    n=len(x["rx"])
    raw=p.reshape(-1,16)
    _,end,tr=fam.simulate(fam.start(u),raw,u[:,None],trace=True)
    rx=x["rx"]
    stamp=np.arange(240)-np.rint(rx[:,:,3]*1000).astype(int)
    ok=(rx[:,:,4]==0)&(stamp>=0)
    signals=tr[:,0,:,:2].reshape(n,4,240,2)
    seen=np.take_along_axis(signals,stamp[:,None,:,None].clip(0),axis=2)
    innovation=np.where(ok[:,None,:,None],(seen-rx[:,None,:,[1,5]])/[.0006,.08],0.)
    loss=(np.sqrt(1.+innovation**2/9.)-1.).sum((2,3))
    params=dict(cut=end[:,0],params=raw,plan=x["plan"].repeat(4,0),gain=x["gain"].repeat(4,0))
    response=truth49(params).reshape(n,4,49,200)
    cost=np.sqrt(((response-x["ref"][:,None,None])**2).mean(-1))*1000.
    return loss,cost


def decide(visible,prediction):
    p=visible["params"]
    w=visible["weight"]
    error,cost=realize(visible,p)
    def choose(v):
        return sum(v[:,j]*w[:,j,None] for j in range(4)).argmin(1)
    picks=[visible["gn"]]
    retained=[]
    for k in range(len(READERS)):
        q=p.copy()
        for i,axis in enumerate(SEL):
            q[:,:,axis]=np.array(BINS[i])[prediction[:,k,i,None]]
        new,price=realize(visible,q)
        accept=new<error
        retained.append(accept.sum(1))
        a=choose(price)
        b=choose(np.where(accept[:,:,None],price,cost))
        # With no accepted change, exactly reuse GN4, even for near-ties.
        picks.extend((a,np.where(accept.any(1),b,visible["gn"])))
    return np.stack(picks,1),np.stack(retained,1)


def rollout(panel,worker):
    cfg=confirm()
    directory=DIR/panel
    dest=directory/"proposal.npy"
    assert json.loads(dest.with_suffix(".done").read_text())==dict(sha=fam.digest(dest),exit=0)
    proposals=np.load(dest)
    e=engine()
    with locked(directory/f"compute_{worker}"):
        for i in range(worker*8,N,16):
            path=directory/f"eval_{i}.npz"
            done=path.with_suffix(".done")
            tag=dict(config=cfg,part=i,proposal=fam.digest(dest),exit=0)
            if done.exists():
                assert json.loads(done.read_text())==dict(tag,sha=fam.digest(path))
                continue
            record(directory/f"compute_{worker}/heartbeat.json",dict(part=i,time=now()))
            with np.load(directory/f"bank_{i}.npz") as d:
                visible={k:d[k] for k in ("params","weight","plan","gain","rx","ref","gn")}
                choices,counts=decide(visible,proposals[i*8:(i+8)*8])
                teacher=decode((as_labels(categories(visible["params"]))*visible["weight"][...,None]).sum(1))
                np.savez(path,pick=choices,counts=counts,teacher=teacher,actual=d["actual"],labels=d["labels"])
            record(done,dict(tag,sha=fam.digest(path)))
            print(panel,i+8,flush=True)
        record(directory/f"compute_{worker}/final.done",dict(exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("fit","generate","predict","rollout"))
    cli.add_argument("--panel",choices=tuple(ROOTS))
    cli.add_argument("--worker",type=int,choices=(0,1))
    a=cli.parse_args()
    if a.phase=="fit": fit()
    elif a.phase=="generate": generate(a.panel)
    elif a.phase=="predict": predict(a.panel)
    else: rollout(a.panel,a.worker)
