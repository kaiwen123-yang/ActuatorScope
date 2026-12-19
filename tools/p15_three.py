"""Separate development root for seed-paired feedback, frozen before data generation."""
import argparse
from pathlib import Path
from unittest.mock import patch
import json
import p15_roll as r

SEED=15121908
N=64
WORK=r.WORK/"feedback_three"
GROUPS=[f"{v}_{s}_{k}" for v in ("base","tuned") for s in ("1440k","14400k")
        for k in (("fork","plain","gru") if v=="base" else ("robust","plain","gru"))]
GROUPS+=["tuned_1440k_energy"]
KEYS=[f"{key}_{s}" for key in GROUPS for s in (5101,5102,5103)]


def run(action,shard):
    lock=r.WORK/"evaluation.lock"
    m=json.loads(lock.read_text())
    assert r.fam.digest(lock)==r.fam.digest(r.OUT/"p15_model_receipt.json")
    assert m["source"]["p15_roll.py"]==r.fam.digest(Path(r.__file__))
    cfg=dict(plan=r.fam.digest(lock),seed=[5101,5102,5103],root=SEED,parents=N,cut=200,
             models=["gn4","signed",*KEYS],sha=r.fam.digest(Path(__file__)),timed=False,hardware=False)
    protocol=WORK/"protocol.json"
    WORK.mkdir(parents=True,exist_ok=True)
    if action=="freeze":
        assert not (WORK/"plant.npz").exists()
        assert all(k in m["models"] for k in KEYS)
        r.record(protocol,cfg)
        print("lock",r.fam.digest(protocol))
        return
    assert json.loads(protocol.read_text())==cfg
    with patch.dict(r.SPLITS,{"feedback":(SEED,N)}),patch.multiple(
            r,ROOT_SEED=SEED,PANEL="feedback",MODELS=KEYS,NAMES=cfg["models"],
            N=N,FOLDER=WORK,freeze=lambda:cfg):
        if action=="data":
            r.data()
        else:
            assert shard is not None
            r.run(shard)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("freeze","data","run"))
    cli.add_argument("--shard",type=int,choices=range(4))
    a=cli.parse_args()
    run(a.action,a.shard)
