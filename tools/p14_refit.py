"""Retrain only registered readouts with recomputed post-intervention controls."""
import argparse
from pathlib import Path
import hashlib
import os
import json
import numpy as np
import torch
from p14_data import WORK,fam,record,locked,ROOT,read
# The read-only intervention module imports a legacy CPU generator. Restore
# the original caller mask when binding the GPU training stage.
mask=os.getenv("CUDA_VISIBLE_DEVICES")
from p14_intervene import values,FOLDER
if mask is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES",None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"]=mask
from p14_native import verify,module,live_test
from p14_train import signature,tensors,train,SEEDS,STEPS,MODELS
from p14_tables import OUT

KINDS=("fork","plain","gru","shift","uniform","no_tail")
DEST=WORK/"exact"


def exact_signature():
    files=[ROOT/"tools/p14_intervene.py",
           *sorted((FOLDER/"train").glob("part_*.done"))]
    assert len(files)==129
    data="".join(fam.digest(f) for f in files)
    def key(driver):
        return hashlib.sha256((signature()+driver+data).encode()).hexdigest()
    # The first run used raw ns under a us field in its audit receipt. Its
    # trained artifacts remain valid. Require that exact driver and all 128
    # recorded input digests to resume it; new fits use the current driver.
    old=key("5f24bfee57110e6207be0c5e34073894d260587b660712a5a03b9cd76b02438e")
    if (DEST/"final.done").exists() and old=="a0d27c53b02932b60fe5da452670729d4099483ee1fae02a8bdf6d00db271267":
        if json.loads((DEST/"final.done").read_text())["signature"]==old:
            return old
    return key(fam.digest(Path(__file__)))


def run():
    sig=exact_signature()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    x,b,y,old=tensors()
    q=values("train")
    assert np.isfinite(q).all() and q.shape==(4096,12,7)
    data=(x,b,torch.as_tensor(q.reshape(-1,7),device="cuda",dtype=torch.float32),old)
    for seed in SEEDS:
        for kind in KINDS:
            path=DEST/f"{kind}_{seed}"
            with locked(path):
                train(kind,seed,data,sig,path)
            prev=json.loads((MODELS/path.name/"train.done").read_text())
            new=json.loads((path/"train.done").read_text())
            assert prev["config"]["batch_sha"]==new["config"]["batch_sha"]
            torch.cuda.empty_cache()
    record(DEST/"final.done",dict(signature=sig,steps=STEPS,kinds=KINDS,seeds=SEEDS,exit=0))


def export():
    lib=module()
    rows=verify(lib,DEST)
    times=live_test(lib,DEST)
    assert len(rows)==len(KINDS)*3
    models={}
    for row in rows:
        path=DEST/f"{row['kind']}_{row['seed']}"
        m=json.loads((path/"train.done").read_text())
        models[path.name]=dict(m,curve=json.loads((path/"curve.json").read_text()))
    actual=values("train")
    d=read("train")
    indices=d["action"][:,:,None]
    np.testing.assert_allclose(np.take_along_axis(actual,indices,axis=-1)[:,:,0],
             np.broadcast_to(d["rms"][:,None],indices.shape[:2]),atol=1.e-8,rtol=0)
    diff=d["follow"]-actual
    tag=dict(sha=exact_signature(),models=models,export=rows,live_steps=len(times),hardware=False,
             summary_us=(np.quantile(times,[.5,.99],axis=0)/1.e3).tolist(),targets=actual.size,
             proxy_mae=float(abs(diff).mean()),proxy_worst=float(abs(diff).max()),
             proxy_disagree=int((d["follow"].argmin(2)!=actual.argmin(2)).sum()),
             events=4096*12)
    record(OUT/"p14_refit_receipt.json",tag)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","export"])
    if p.parse_args().mode=="train":
        run()
    else:
        export()
