"""No training or teacher labels in this inference entry point. One forecast per visible history."""
from pathlib import Path
import sys,time
import numpy as np
import torch as t
from core38 import D,DOC,SRC,SEEDS,read,sha,signed,save,write
from firmware38 import X,PAIRS,names,read_case
import latent_predict38 as pred

MODELS=("belief","point","neural","nodiff","history","signals","blind4","joint","gru","equal","full")
ACTORS=tuple((m,seed)for m in MODELS for seed in pred.MODELS[m])
STORE=X/"forecasts"
SIG=STORE/"locked.json"


def inputs():
    m=read(X/"tables/inputs.json")
    for tag,profile in PAIRS:
        p,_,label=names(tag,profile)
        assert sha(label)==m["cases"][tag+"_"+profile] and read(label)["input"]==sha(p)
    return sha(X/"tables/inputs.json")


def file(m,s,tag,profile):
    token="base" if profile=="release" else profile
    return STORE/f"{m}_{s}_{tag}_{token}.npz"


@t.inference_mode()
def predict(m,s):
    assert (m,s) in ACTORS
    pred.setup()
    net=pred.network(m,s)
    stamp=pred.signature(m,s)
    seen={}
    tick=time.monotonic()
    for tag,profile in PAIRS:
        b=read_case(tag,profile)
        n=len(b["cmd"])
        assert n==1024
        chunks=[pred.partial(m,net,{k:v[j:j+256] for k,v in b.items()}) for j in range(0,n,256)]
        y={k:np.concatenate([q[k] for q in chunks])for k in chunks[0]}
        np.testing.assert_allclose(y["open"][:,1,:2],y["open"][:,3,:2],atol=2.e-5,rtol=1.e-5)
        if tag=="xf_future":
            for v in y.values():
                np.testing.assert_allclose(v[::2],v[1::2],atol=3.e-5,rtol=1.e-5)
        f=file(m,s,tag,profile)
        save(f,**y)
        seen[f.name]=sha(f)
        print(m,s,tag,profile,flush=True)
    assert stamp==pred.signature(m,s)
    write(STORE/f"{m}_{s}.json",dict(source=stamp,files=seen,protocol=sha(X/"tables/inputs.json"),
        laws=[list(q)for q in pred.old.HELD],program=signed(__file__,pred.__file__),seconds=time.monotonic()-tick))


def lock():
    verified={}
    version=inputs()
    for m,s in ACTORS:
        f=STORE/f"{m}_{s}.json"
        meta=read(f)
        assert meta["source"]==pred.signature(m,s) and meta["protocol"]==version
        assert meta["laws"]==[list(q)for q in pred.old.HELD]
        assert meta["program"]==signed(__file__,pred.__file__)
        for tag,profile in PAIRS:
            path=file(m,s,tag,profile)
            assert sha(path)==meta["files"][path.name]
        verified[f.stem]=sha(f)
    assert len(verified)==33
    write(SIG,dict(inputs=version,actors=verified,files=len(verified)*len(PAIRS)))
    print("verified",len(verified)*len(PAIRS))


if __name__=="__main__":
    job=sys.argv[1]
    if job=="lock":
        lock()
    else:
        predict(job,int(sys.argv[2]))
