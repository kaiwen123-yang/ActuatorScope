"""Read-only transfer of the P13C observer to the P13H free native task."""
import numpy as np
import json
import os
from pathlib import Path
from p13_views import CUT, WORK, signature, Engine, single, fam, truth49,FIELDS
from p11_dag import locked,now,record

os.environ["JAX_PLATFORMS"]="cpu"
from p13_contact import data,design


def pack(first,count):
    ids = np.arange(first,first+count)
    d = data(ids,None,True)
    committed = np.concatenate([design(int(i))[0] for i in ids])[:,CUT:]
    np.testing.assert_array_equal(committed,d["rx"][:,CUT:,0])
    return d,committed


def collect():
    folder = WORK/"fresh"
    signature_local = dict(signature(),contact=fam.digest(Path(__file__).with_name("p13_contact.py")),
                           converter=fam.digest(Path(__file__)))
    engine = Engine(WORK/"build")
    fam._LIB = engine.lib.rollout
    with locked(folder):
        for i in range(512,1024,8):
            out = folder/f"{i}.npz"
            marker = out.with_suffix(".done")
            if marker.exists():
                assert json.loads(marker.read_text())==dict(code=signature_local,output=fam.digest(out),exit=0)
                continue
            record(folder/"heartbeat.json",dict(first=i,updated=now()))
            d,commit = pack(i,8)
            x = [single(engine,*(d[key][j] for key in ("rx","plan","gain","ref")),commit[j]) for j in range(64)]
            visible = {k:np.stack([a[k] for a in x]) for k in FIELDS}
            y = truth49(d)
            np.testing.assert_array_equal(y[:,::8],d["labels"])
            visible.update(ref=(1000*d["ref"]).astype("f"),truth=(1000*y).astype("f"))
            assert np.isfinite(y).all()
            np.savez(out,**visible)
            record(marker,dict(code=signature_local,output=fam.digest(out),exit=0))
            print(i+8,flush=True)
        record(folder/"final.done",dict(code=signature_local,parents=512,exit=0))


def read_fresh():
    folder = WORK/"fresh"
    sig = dict(signature(),contact=fam.digest(Path(__file__).with_name("p13_contact.py")),
               converter=fam.digest(Path(__file__)))
    assert json.loads((folder/"final.done").read_text())==dict(code=sig,parents=512,exit=0)
    for i in range(512,1024,8):
        path = folder/f"{i}.npz"
        assert json.loads(path.with_suffix(".done").read_text())==dict(code=sig,output=fam.digest(path),exit=0)
        with np.load(path) as f:
            yield {k:f[k] for k in f.files}


if __name__=="__main__":
    collect()
