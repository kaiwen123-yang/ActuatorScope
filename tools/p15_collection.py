"""Bind the registered base grid and separate development extensions before new labels."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import p15_eval as ev
import p15_precision as prec
import p15_more as more
from p15_train import BASE,SEEDS,WORK,OUT,ROOT,fam,record,now
from p15_extend import SCALES

original_members=ev.models
original_restore=ev.restore


def members():
    all_models=original_members()
    for prefix,folder,sizes in (("more",more.MODELS,{s:BASE for s in SCALES}),("tuned",prec.DIR,prec.SPECS)):
        for size,kinds in sizes.items():
            for k in kinds:
                for seed in SEEDS:
                    name=f"{size}_{k}_{seed}"
                    all_models[f"{prefix}_{name}"]=folder/name
    assert len(all_models)==132
    return all_models


def restore(folder,device="cuda"):
    # The registered reader recognizes the 2,048-step continuation directory.
    if folder.parent in (more.MODELS,prec.DIR):
        factory=prec.ReliableWorld if folder.parent==prec.DIR else ev.WorldFork
        with patch.multiple(ev,EXTRA=folder.parent,WorldFork=factory):
            return original_restore(folder,device)
    return original_restore(folder,device)


def freeze():
    cfg=ev.receipt()
    cfg["roots"]["additional"]=more.ADDED[0]
    for k in ("p15_collection.py","p15_more.py","p15_precision.py","p15_tables.py","p15_roll.py"):
        cfg["source"][k]=fam.digest(ROOT/"tools"/k)
    samplers={}
    for key,folder in members().items():
        if key in cfg["models"]:
            continue
        info=json.loads((folder/"train.done").read_text())
        c=info["config"]
        assert info["exit"]==0 and c["steps"]==2048 and fam.digest(folder/"last.pt")==info["checkpoint"]
        if folder.parent==prec.DIR:
            parent=f'base_{c["size"]}_{prec.base_kind(c["kind"])}_{c["seed"]}'
            before=cfg["models"][parent]
            assert json.loads((folder/"origin.json").read_text())["sha"]==before["checkpoint"]
            assert before["trace"]==info["trace"][:8]
            assert c["sampling"]==cfg["models"][parent.replace("base_","long_")]["config"]["sampling"]
        else:
            assert samplers.setdefault(c["seed"],c["sampling"])==c["sampling"]
        cfg["models"][key]=info
    assert len(cfg["models"])==132
    cfg["extra_data"]=[fam.digest(x) for x in sorted((WORK/"data/additional").glob("part_*.done"))]
    assert len(cfg["extra_data"])==384
    cfg["roll"]={"seed":5101,"parents":32,"panel":"repeat","deadline":False}
    target=WORK/"evaluation.lock"
    if target.exists():
        assert json.loads(target.read_text())==json.loads(json.dumps(cfg))
    else:
        record(target,cfg)
        record(WORK/"frozen.json",dict(locked_at=now(),sha=fam.digest(target)))
    record(OUT/"p15_model_receipt.json",cfg)
    assert fam.digest(target)==fam.digest(OUT/"p15_model_receipt.json")
    print("LOCK",fam.digest(target),len(cfg["models"]),flush=True)


def run(panel,wait=False):
    if panel!="dev":
        cfg=json.loads((WORK/"evaluation.lock").read_text())
        for name,sha in cfg["source"].items():
            path=ROOT/"tools"/name
            if name=="p15_world.py": path=path.with_name("fork")/name
            assert fam.digest(path)==sha,name
    with patch.multiple(ev,models=members,restore=restore):
        ev.run(panel,wait)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("panel",choices=("dev","freeze","repeat","shift"))
    cli.add_argument("--wait",action="store_true")
    a=cli.parse_args()
    if a.panel=="freeze":
        freeze()
    else:
        run(a.panel,a.wait)
