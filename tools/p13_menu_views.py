"""Target-distribution training and evaluation. HM changes the menu of T1 only."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p13_views import (CUT,FIELDS,WORK,ROOT,single,truth49,signature,Engine,fam,
                       locked,record,now)

OUT = WORK/"menu"
SPLITS = {"dev":(13121631,512),"repeat":(13121652,512)}


def tag(split):
    return dict(source={**signature(),**{p.name:fam.digest(p) for p in (
        Path(__file__),ROOT/"tools/p13_contact_menu.py",ROOT/"tools/p13_contact_precision.py",
        ROOT/"tools/p13_contact.py",ROOT/"results/p13_contact_menu_lock.json")}},
        root=SPLITS[split][0],cut=CUT,hardware=False)


def pack(first,n,split):
    # Import the CPU-only history generator only for materialization.
    import p13_contact_menu as menu
    seed,count=SPLITS[split]
    assert first>=0 and first+n<=count
    ids=np.arange(first,first+n)
    raw=menu.raw(ids,seed)
    raw["parent"]=ids.repeat(8)
    if split=="dev":
        issued=np.concatenate([menu.h.design(int(i))[0] for i in ids])
    else:
        with patch.object(menu.hp,"SEED",seed),patch.object(menu.hp,"SIZE",4096):
            issued=np.concatenate([menu.hp.independent_design(int(i),seed)[0] for i in ids])
    np.testing.assert_array_equal(issued,raw["rx"][:,:,0])
    np.testing.assert_array_equal(raw["gain"][::32],np.tile(menu.MENU,(n//4,1)))
    return raw,issued[:,CUT:].copy()


def collect(split,pilot):
    folder=OUT/split
    total=8 if pilot else SPLITS[split][1]
    sig=tag(split)
    engine=Engine(OUT/"build")
    fam._LIB=engine.lib.rollout
    with locked(folder):
        for first in range(0,total,8):
            out=folder/f"part_{first:04d}.npz"
            done=out.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(sig=sig,first=first,sha=fam.digest(out),exit=0)
                continue
            record(folder/"heartbeat.json",dict(first=first,updated=now()))
            d,u=pack(first,8,split)
            inputs=[single(engine,*(d[k][j] for k in ("rx","plan","gain","ref")),u[j]) for j in range(64)]
            x={k:np.stack([v[k] for v in inputs]) for k in FIELDS}
            y=truth49(d)
            old,_,_=fam.simulate(d["cut"],d["params"],d["plan"],d["gain"])
            np.testing.assert_array_equal(y[:,::8],old)
            prefix=y.reshape(64,7,7,200)[:,:,:,:18]
            assert (prefix==prefix[:,:,:1]).all()
            np.savez(out,**x,ref=(d["ref"]*1000).astype("f"),truth=(y*1000).astype("f"))
            record(done,dict(sig=sig,first=first,sha=fam.digest(out),exit=0))
            print(split,first+8,flush=True)
        record(folder/("pilot.done" if pilot else "final.done"),dict(sig=sig,parents=total,exit=0))


def read_menu(split):
    folder=OUT/split
    sig=tag(split)
    assert json.loads((folder/"final.done").read_text())==dict(sig=sig,parents=SPLITS[split][1],exit=0)
    for first in range(0,SPLITS[split][1],8):
        path=folder/f"part_{first:04d}.npz"
        assert json.loads(path.with_suffix(".done").read_text())==dict(sig=sig,first=first,sha=fam.digest(path),exit=0)
        with np.load(path,allow_pickle=False) as f:
            yield {k:f[k] for k in f.files}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=list(SPLITS))
    cli.add_argument("--pilot",action="store_true")
    opt=cli.parse_args()
    collect(opt.split,opt.pilot)
