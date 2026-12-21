"""Two extra regular-observation simulation cohorts after the primary study."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse
from p19_bench import digest
import p26_repeat as rep
import p25_prepare as prep
import p26_core as core

ROOTS={"check1":30122107,"check2":30122108}


def job(args):
    t,k,i=args
    rep.SEED=ROOTS[k]
    with patch.object(rep,"PANELS",("dense",)),patch.dict(prep.SETUP,extra30=digest(Path(__file__))):
        return rep.prepare((t/"pair"/k,i))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("t",type=Path);cli.add_argument("--jobs",type=int,default=8)
    a=cli.parse_args()
    tasks=[]
    for k in ROOTS:
        d=a.t/"pair"/k/"dense"
        (d/"fresh").mkdir(exist_ok=True,parents=True);(d/"bank").mkdir(exist_ok=True)
        prep.f.r.build(d/"fresh",True);prep.pc.native(d/"fresh");prep.pc.native(d);core.library(d)
        tasks.extend((a.t,k,i) for i in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as workers:
        assert list(workers.map(job,tasks))==[r[2] for r in tasks]
    print("PASS two new dense groups")
