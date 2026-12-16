"""Second development experiment. No test or calibration label is used to fit the ranker."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
WORK=ROOT/"local/p13/neural/menu/switch"
PARTS={"cal":(13121694,128,0),**{f"repeat{i}":(13121695,256,i*256) for i in range(4)}}
TOL=1.
RANK=117


def actions(z,key):
    # Inputs to the policy: two proposed actions and predicted costs only.
    a,b=z[key+"_pick"][:,[0,2]].astype(int).T
    bill=z[key+"_bridge"].astype(float)
    assert (b==bill.argmin(1)).all() and bill.shape==(len(a),49)
    return a,b,bill


def features(a,b,j):
    n=len(j)
    i=np.arange(n)
    rel=np.log1p(np.maximum(0.,j-j.min(1,keepdims=True)))
    minimum=rel.reshape(n,7,7)
    t=np.eye(4)[(i//8)%4]
    codes=np.concatenate([np.eye(7)[ids] for ids in (a//7,b//7,a%7,b%7)],1)
    z=np.stack([rel[i,a],np.sqrt(rel[i,a]),np.log1p(j.min(1)),rel.mean(1),rel.max(1),
                np.sort(rel,axis=1)[:,1],minimum.min(2).mean(1),minimum.min(1).mean(1),
                (a//7!=b//7).astype(float),(a%7!=b%7).astype(float)],1)
    base=np.concatenate([t,codes,z],1)
    # Known task and candidate indices may be used. No identifiers of the
    # parent or drive, fitted true parameters, labels or continuation inputs.
    return np.concatenate([base,rel,(t[:,:,None]*np.concatenate([codes,z],1)[:,None]).reshape(n,-1)],1)


def benefit(z,key,a,b):
    j=z[key+"_actual"]
    i=np.arange(len(j))
    return j[i,a]-j[i,b]


def fit(train):
    a,b,j=actions(train,"R")
    change=a!=b
    x=features(a,b,j)[change]
    target=benefit(train,"R",a,b)[change]
    u=np.sign(target)*np.log1p(abs(target))
    mean=x.mean(0)
    scale=x.std(0).clip(.05)
    x=(x-mean)/scale
    beta=np.linalg.solve(x.T@x+100.*np.eye(x.shape[1]),x.T@(u-u.mean()))
    return mean,scale,beta,u.mean()


def rank(z,key,model):
    a,b,j=actions(z,key)
    x=features(a,b,j)
    m,s,w,c=model
    return np.where(a!=b,(x-m)/s@w+c,-np.inf)


def cutoff(z,s):
    a,b,_=actions(z,"C")
    y=benefit(z,"C",a,b)
    worst=np.where(y< -TOL,s,-np.inf).reshape(-1,8).max(1)
    assert len(worst)==128
    return max(0.,float(np.sort(worst)[RANK-1]))


def freeze():
    src=OUT/"p13_locked_stats.npz"
    with np.load(src,allow_pickle=False) as z:
        model=fit(z)
    return dict(train_root=13121692,calibration_root=13121694,evaluation_root=13121695,
                cal_parents=128,parents=1024,seed=5101,ridge=100.,relative_harm_mrad=TOL,rank=RANK,
                training=hashlib.sha256(src.read_bytes()).hexdigest(),
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                columns=len(model[0]),hardware=False)


def main(action):
    import p13_replicate as replica
    from p11_dag import record,locked
    lock=WORK/"fit.json"
    cfg=freeze()
    if action=="freeze":
        WORK.mkdir(parents=True,exist_ok=True)
        if not lock.exists():
            record(lock,cfg)
        assert json.loads(lock.read_text())==cfg
        print(cfg)
        return
    assert json.loads(lock.read_text())==cfg
    replica.PARTS,replica.WORK=PARTS,WORK
    if action in PARTS:
        with replica.partition(action):
            replica.mv.collect(action,True)
            replica.mv.collect(action,False)
        return
    import p13_locked as first
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    first.WORK=WORK
    first.KEYS=["bridge_5101"]
    with first.mm.readers():
        model,meta,_=first.mm.io.restore("bridge",5101,"cuda")
    cfg["checkpoint"]=meta["hashes"]["last.pt"]
    with locked(WORK/"inference"):
        with np.load(OUT/"p13_locked_stats.npz",allow_pickle=False) as train:
            ranker=fit(train)
        nets={"bridge_5101":model}
        result=first.forward(nets,True)
        threshold=cutoff(result,rank(result,"C",ranker))
        cfg["threshold"]=threshold
        cal=WORK/"calibrated.json"
        if not cal.exists():
            record(cal,cfg)
        assert cfg==json.loads(cal.read_text())
        print("locked",threshold,flush=True)
        result.update(first.forward(nets,False))
        path=OUT/"p13_switch_stats.npz"
        np.savez_compressed(path,**result)
        cfg["output"]=hashlib.sha256(path.read_bytes()).hexdigest()
        record(OUT/"p13_switch_receipt.json",cfg)
        record(WORK/"inference/final.done",dict(exit=0,sha=cfg["output"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["freeze","infer",*PARTS])
    main(cli.parse_args().action)
