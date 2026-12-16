"""Independent development evaluation after 66dee40, no fitting or selection on the new root."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from p13_replicate import blocks,WORK
import p13_mismatch as mm
from p13_train import SEEDS,ROOT,digest,record,locked
from p13_infer import compare
import p13_infer as infer

OUT=ROOT/"results"
KEYS=[f"{k}_{s}" for k in mm.KINDS for s in SEEDS]


@torch.inference_mode()
def forward(models,cal):
    # Homogeneous GPU batch for the same set of actors and share the original
    # branch labels. Keep predicted costs only for the locked risk controller.
    costs=[]
    def predict(net,x):
        result=mm.train.predict(net,x)
        if net is models[KEYS[0]]:
            costs.append(result[0].cpu().numpy())
        return result
    key="C" if cal else "R"
    with patch.multiple(infer,predict=predict,read_fresh=lambda:blocks(cal),WORK=WORK):
        results=compare(key,models)
    choices=results[key+"_pick"]
    j=np.concatenate(costs)
    assert np.array_equal(choices[:,2],j.argmin(1))
    assert j.shape==(1024 if cal else 8192,49)
    results[key+"_bridge"]=j
    return results


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert KEYS[0]=="bridge_5101"
    cfg=json.loads((mm.OUT/"models.done").read_text())
    assert cfg["signature"]==mm.signature() and cfg["exit"]==0
    models,hashes={},{}
    with mm.readers():
        for key in KEYS:
            k,s=key.split("_")
            models[key],meta,_=mm.io.restore(k,int(s),"cuda")
            hashes[key]=meta["hashes"]["last.pt"]
    result=forward(models,True)
    costs=result["C_bridge"].astype(float)
    y=result["C_actual"]
    i=np.arange(len(y))
    a,b=result["C_pick"][:,[0,2]].T
    diff=costs[i,a]-costs[i,b]-(y[i,a]-y[i,b])
    slack=max(0.,float(np.sort(diff.reshape(-1,8).max(1))[116]))
    lock=dict(sha=hashes,calibration_root=13121693,evaluation_root=13121692,
              parents=[128,1024],threshold=slack,rank=117,hardware=False,
              source=digest(Path(__file__)),data=digest(Path(__file__).with_name("p13_replicate.py")))
    path=WORK/"cutoff.json"
    if path.exists():
        assert json.loads(path.read_text())==lock
    else:
        record(path,lock)
    print("fixed calibrated threshold mrad",slack,flush=True)
    result.update(forward(models,False))
    path=OUT/"p13_locked_stats.npz"
    np.savez_compressed(path,labels=["gn","signed",*KEYS],**result)
    record(OUT/"p13_locked_receipt.json",dict(lock=lock,output=digest(path)))
    record(WORK/"inference/final.done",dict(exit=0,sha=digest(path)))


if __name__=="__main__":
    with locked(WORK/"inference"):
        run()
