"""Freeze compact development diagnostics. HM Q is never an input to the predictor."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from p14_data import WORK,OUT,fam,read,record
from p14_native import Native,module,KINDS


def collect(qpath):
    lib=module()
    valid=json.loads((WORK/"native_v2.json").read_text())
    assert valid["exit"]==0
    first={}
    if (WORK/"native.json").exists():
        first=json.loads((WORK/"native.json").read_text())
        assert [(r["weights"],r["id_diff"]) for r in first["rows"]]==[
                (r["weights"],r["raw_id_diff"]) for r in valid["rows"]]
    src=WORK/"models"
    lock=json.loads((src/"final.done").read_text())
    assert lock["exit"]==0 and tuple(lock["kinds"])==KINDS
    d=read("hm")
    q=np.load(qpath,allow_pickle=False)
    assert q.shape==d["bill"].shape==(1024,12,7)
    expected=np.take_along_axis(q,d["action"][:,:,None],axis=2)
    np.testing.assert_allclose(expected[:,:,0],np.broadcast_to(d["rms"][:,None],(1024,12)),atol=1.e-8)
    rows=[]
    models={}
    for kind in KINDS:
        for seed in lock["seeds"]:
            net=Native(lib,kind,seed)
            meta=json.loads((net.folder/"train.done").read_text())
            assert meta["config"]["signature"]==lock["signature"]
            action,_=net.score(d["features"],d["bill"])
            rows.append(action)
            models[net.folder.name]=dict(meta,curve=json.loads((net.folder/"curve.json").read_text()))
    path=OUT/"p14_labels_stats.npz"
    np.savez_compressed(path,labels=list(models),pick=np.asarray(rows,dtype="u1"),
            q=q,follow=d["follow"],fixed=d["fixed"],bill=d["bill"],gn=d["action"],rms=d["rms"])
    record(OUT/"p14_labels_receipt.json",dict(models=models,lock=lock,check=valid,original_summary_us=first.get("summary_us"),
             sha=fam.digest(path),q=fam.digest(qpath),hardware=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("q",type=Path)
    collect(cli.parse_args().q)
