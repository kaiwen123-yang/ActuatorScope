"""Restore exact GN4/signed 49-way score vectors before changing the candidate pool."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p15_tables import OUT,hash_file
import p15_data as d
from p16_pools import PANELS,decompose


def score_one(e,rx,u,g,ref,committed):
    with d.Observer(e,rx[:200],u,g,ref,committed,cut=200) as m:
        m.prepare(0,0)
        m.update(rx[200:])
        f = m.features()
        price = np.stack([sum(f["weight"][i]*f[k][i] for i in range(4))
                          for k in ("raw_cost","cost")])
        np.testing.assert_array_equal(price.argmin(1),m.indices[1:3])
        return price


def run(panel):
    n = PANELS[panel][1]
    work = d.ROOT/"local/p16/native"
    e = d.Engine(work/"build")
    d.fam._LIB = e.lib.rollout
    src = OUT/f"p15_depth_{panel}.npz"
    assert hash_file(src)==json.loads(src.with_suffix(".json").read_text())["sha"]
    with np.load(src,allow_pickle=False) as z:
        assert z["labels"].tolist()[:2]==["gn4","signed"]
        y,pick = z["actual"],z["chosen"][:2]
    jobs = []
    for start in range(0,n,8):
        with patch.dict(d.SPLITS,PANELS):
            base,committed = d.raw(panel,start,8)
        price = np.stack([score_one(e,*[base[k][i] for k in ("rx","plan","gain","ref")],v)
                          for i,v in enumerate(committed)],axis=1)
        ix=slice(start*8,(start+8)*8)
        np.testing.assert_array_equal(price.argmin(-1),pick[:,ix])
        jobs.append(price)
        print(panel,start+8,"native",flush=True)
    price=np.concatenate(jobs,axis=1)
    rebuilt=OUT/f"p16_pools_{panel}.npz"
    with np.load(rebuilt,allow_pickle=False) as z:
        former=z["choices"][:2,:,3]
    delta=np.take_along_axis(price,former[:,:,None],axis=2)[:,:,0]-price.min(2)
    target=OUT/f"p16_native_{panel}.npz"
    np.savez_compressed(target, choices=np.stack([decompose(p,y) for p in price]),gap=delta)
    info=dict(digest=hash_file(target),generator=hash_file(Path(__file__)),source=hash_file(src),
              pools=hash_file(rebuilt),panel=panel,parents=n,hardware=False)
    target.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("panel",choices=PANELS)
    run(arg.parse_args().panel)
