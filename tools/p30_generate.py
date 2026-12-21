"""New ordinary, shifted and shared-continuation cohorts for P30 development."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import p29_generate as prev
import p26_repeat as rep
import p25_prepare as prep
import p26_core as core
from p19_bench import digest

ROOTS={"first":30122101,"second":30122102,"shift":30122103,"feedback":30122104}
CODE=digest(Path(__file__))


def generate_part(job):
    root,name,j=job
    with patch.dict(prev.ROOTS,**ROOTS),patch.dict(prep.SETUP,change30=CODE):
        return prev.worker((root,name,j))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("t",type=Path);p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    jobs=[]
    for k in ROOTS:
        for view in rep.PANELS:
            part=a.t/"new"/k/view
            (part/"fresh").mkdir(parents=True,exist_ok=True)
            (part/"bank").mkdir(exist_ok=True)
            prep.f.r.build(part/"fresh",True)
            prep.pc.native(part/"fresh")
            prep.pc.native(part)
            core.library(part)
        jobs.extend((a.t/"new",k,j) for j in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as workers:
        assert list(workers.map(generate_part,jobs))==[k[-1] for k in jobs]
    print("PASS paired P30 development roots")
