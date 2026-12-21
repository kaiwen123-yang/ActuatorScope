"""Independent inputs for multi-step simulated replanning, initial dense feedback."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import p25_prepare as p
import p26_repeat as gen
import p26_core as core
from p19_bench import digest

SEED=30122105


def make(job):
    root,j=job
    gen.SEED=SEED
    with patch.object(gen,"PANELS",("dense",)),patch.dict(p.SETUP,rolling=digest(Path(__file__))):
        return gen.prepare((root,j))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("t",type=Path);cli.add_argument("--jobs",type=int,default=8)
    args=cli.parse_args();root=args.t/"roll"
    d=root/"dense"
    (d/"fresh").mkdir(exist_ok=True,parents=True)
    (d/"bank").mkdir(exist_ok=True)
    p.f.r.build(d/"fresh",True)
    p.pc.native(d/"fresh");p.pc.native(d);core.library(d)
    tasks=[(root,i) for i in range(0,256,32)]
    with ProcessPoolExecutor(args.jobs) as workers:
        assert list(workers.map(make,tasks))==[i for _,i in tasks]
    print("PASS receding-horizon inputs",SEED)
