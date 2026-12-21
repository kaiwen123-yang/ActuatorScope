"""Predeclared extra ordinary development cohorts. No changes to original P29 generators."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from unittest.mock import patch
from p19_bench import digest
import p25_prepare as prep
import p26_repeat as rep
import p26_core as core

EXTRA={f"fresh{j}":29122104+j for j in range(1,5)}
CODE=digest(Path(__file__))


def one(task):
    c,key,j=task
    rep.SEED=EXTRA[key]
    with patch.object(rep,"PANELS",("dense",)),patch.dict(prep.SETUP,additional=CODE):
        return rep.prepare((c/key,j))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path);cli.add_argument("--jobs",type=int,default=10)
    a=cli.parse_args()
    tasks=[]
    for key in EXTRA:
        part=a.root/key/"dense"
        (part/"fresh").mkdir(parents=True,exist_ok=True)
        (part/"bank").mkdir(exist_ok=True)
        prep.f.r.build(part/"fresh",True)
        prep.pc.native(part/"fresh")
        prep.pc.native(part)
        core.library(part)
        tasks.extend((a.root,key,j) for j in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as workers:
        assert list(workers.map(one,tasks))==[t[-1] for t in tasks]
    print("PASS 4 x 256 new dense parents only")
