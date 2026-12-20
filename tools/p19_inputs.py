"""Streaming MAT-v5 reader. Model inputs are an explicit allow list. Indices stay separate."""
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from p19_bench import BLOCK, VIEWS, RES, SEEDS, digest, require


def paths(root,split,first):
    root=Path(root)
    require(split in SEEDS and 0<=first<SEEDS[split][1] and first%BLOCK==0,"block")
    folder=root/split/f"{first:04d}"
    receipt=json.loads((folder/"done.json").read_text(encoding="utf8"))
    meta=receipt["identity"]
    require((meta["version"],meta["steps"]) in (("P19-RK4-8-v1",8),("P19-RK4-64-v1",64)) and meta["digital"] is True
            and (meta["split"],meta["seed"],meta["first"],meta["parents"])==
            (split,SEEDS[split][0],first,BLOCK),"wrong acquisition")
    return folder,receipt


def verified(folder,receipt,name):
    f=folder/(name+".mat")
    require(digest(f)==receipt[name],"digest mismatch "+name)
    return {k:v for k,v in loadmat(f).items() if not k.startswith("__")}


def check_key(key,split,first):
    wanted=np.array([(SEEDS[split][0],i,h,v) for i in range(first,first+BLOCK)
                     for h in range(2) for v in range(4)],np.int32)
    require(np.array_equal(key,wanted),"misaligned parent keys")


def visible(d,view):
    require(view in VIEWS,"unknown view")
    require(set(d)=={"key","u","plan","gain","ref","counts","fresh","age","feedback_step"},
            "unexpected model field")
    n=BLOCK*8
    for k,shape in {"u":(n,240),"plan":(n,7,200),"gain":(n,7),"ref":(n,200),
                    "counts":(n,5,240,2),"fresh":(n,5,240),"age":(n,5,240)}.items():
        require(d[k].shape==shape and np.isfinite(d[k]).all(),"bad "+k)
    require(d["feedback_step"].shape==(1,1) and float(d["feedback_step"].item())==.0001,
            "feedback contract")
    j=VIEWS.index(view)
    flags=d["fresh"][:,j]
    require(np.isin(flags,(0,1)).all() and not flags[:,:3].any(),"bad availability")
    valid=flags.astype(bool)
    age=d["age"][:,j]
    require(np.isin(age,(1,2,3)).all() and (view=="clock" or (age==2).all()),"age metadata")
    if view=="slow":
        require(not valid[:,np.arange(240)%4!=0].any(),"slow packet off grid")
    if view=="clock":
        source=np.arange(240)-age.astype(int)
        require((source[valid]>=0).all() and (source[valid]<np.broadcast_to(np.arange(240),valid.shape)[valid]).all(),
                "acausal source")
        require(all(np.all(np.diff(s[ok])>0) for s,ok in zip(source,valid)),"duplicate source")
    counts=d["counts"][:,j]
    require(not counts[~valid].any(),"filled missing row")
    # Forward-fill only previously received samples; never interpolate from the future.
    xy=counts*np.array([RES[j],.01])
    last=np.maximum.accumulate(np.where(valid,np.arange(1,241),0),axis=1)
    dummy=np.stack((d["u"][:,0],np.zeros(n)),axis=1)
    held=np.concatenate((dummy[:,None],xy),axis=1)[np.arange(n)[:,None],last]
    a,iq=held[:,:,0],held[:,:,1]
    speed=1000*np.diff(a,axis=1,prepend=a[:,:1])
    rx=np.stack((d["u"],a,speed,age*.001,~valid,iq,np.full_like(a,RES[j]),
                 np.full_like(a,int(view=="clock"))),axis=-1)
    return dict(rx=rx,plan=d["plan"],gain=d["gain"],ref=d["ref"],feedback_step=.0001)


def inputs(root,split,first,view="rotor"):
    folder,receipt=paths(root,split,first)
    d=verified(folder,receipt,"inputs")
    check_key(d["key"],split,first)
    return visible(d,view),d["key"]


def targets(root,split,first,key):
    """Explicit supervisory path. Never append these fields to model inputs."""
    folder,receipt=paths(root,split,first)
    check_key(key,split,first)
    d=verified(folder,receipt,"labels")
    require(np.array_equal(d["key"],key),"labels from a different block")
    y=d["y"]
    require(y.shape==(len(key),7,200,6) and np.isfinite(y).all(),"label layout")
    return dict(iq_A=y[...,2],drive_Nm=.5994*y[...,2],shaft_Nm=y[...,3],
                mean_shaft_Nm=d["mean_shaft"],q_rad=y[...,4],speed_rad_s=y[...,5],
                external_Nm=d["external"][:,240:])


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    x,index=inputs(args.root,"train",0)
    print("model",x["rx"].shape,x["plan"].shape)
    print("labels",{k:v.shape for k,v in targets(args.root,"train",0,index).items()})
