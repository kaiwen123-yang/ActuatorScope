"""Additional fresh simulation root, generated after P26 repeat was examined."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import p25_prepare as prep
import p26_core as core

ROOT=26122003

def produce(args):
    dest,j=args
    core.ROOTS["fresh"]=ROOT
    with patch.object(prep,"SEED",ROOT),patch.dict(prep.SETUP,seed=ROOT):
        prep.part((dest/"fresh",j))
    return core.prepare((dest,"fresh",j))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    a=cli.parse_args()
    (a.out/"bank").mkdir(parents=True,exist_ok=True)
    (a.out/"fresh").mkdir(exist_ok=True)
    prep.f.r.build(a.out/"fresh",True)
    prep.pc.native(a.out/"fresh")
    prep.pc.native(a.out)
    core.library(a.out)
    starts=list(range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(produce,[(a.out,s) for s in starts]))==starts
    print("PASS",ROOT,256)
