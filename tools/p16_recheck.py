"""Fixed extension of the original shadow experiment. Development parents 32..127 only."""
import argparse
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT,hash_file

STARTS=tuple(range(32,128,8))
DIR=OUT.parent/"local/p16/repeat"
PROTOCOL="b3ae85d967c410eba0f51b996f7b15546a768a21"


def specification():
    base=OUT/"p16_shadow.json"
    return dict(parent_receipt=hash_file(base),code=hash_file(Path(__file__)),
                protocol=PROTOCOL,first=32,count=96,root=16000101,hardware=False)


def part(offset, cfg):
    file=DIR/f"block_{offset}.npz"
    meta=json.loads(file.with_suffix(".json").read_text())
    assert meta==dict(config=cfg,offset=offset,sha=hash_file(file))
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def run(worker):
    import p16_shadow as base
    cfg=specification()
    assert base.config()==json.loads((OUT/"p16_shadow.json").read_text())["config"]
    DIR.mkdir(exist_ok=True,parents=True)
    e=base.engine()
    lib=base.library(base.CACHE/"check")
    for offset in STARTS[worker::4]:
        dest=DIR/f"block_{offset}.npz"
        if not dest.exists():
            values=base.block(e,lib,offset)
            tmp=dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,**values)
            tmp.replace(dest)
            receipt=dict(config=cfg,offset=offset,sha=hash_file(dest))
            dest.with_suffix(".json").write_text(json.dumps(receipt))
        part(offset,cfg)
        print("PASS",offset,flush=True)


def collect():
    cfg=specification()
    parts=[part(offset,cfg) for offset in STARTS]
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    target=OUT/"p16_recheck.npz"
    np.savez_compressed(target,**data)
    receipt=dict(config=cfg,verified=True,sha=hash_file(target),starts=list(STARTS))
    target.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker",type=int,choices=range(4))
    group.add_argument("--collect",action="store_true")
    cmd=cli.parse_args()
    collect() if cmd.collect else run(cmd.worker)
