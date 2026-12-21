"""New P32 development inputs only. Do not mutate previous Python modules on disk."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import argparse
import p31_inputs as source
from p19_bench import digest

SPEC={"nominal":(32122101,1.),"heavy":(32122101,1.65),"shift":(32122102,1.65)}
ID=digest(Path(__file__))


def setup():
    return patch.dict(source.SPECS,SPEC,clear=True)


def build(job):
    with setup(),patch.dict(source.prep.SETUP,setup32=ID):
        return source.worker(job)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("v",type=Path);p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    jobs=[]
    for k in SPEC:
        root=a.v/"roots"/k/"dense"
        (root/"fresh").mkdir(exist_ok=True,parents=True);(root/"bank").mkdir(exist_ok=True)
        source.prep.f.r.build(root/"fresh",True);source.prep.pc.native(root/"fresh")
        source.prep.pc.native(root);source.core.library(root)
        jobs.extend((a.v,k,j) for j in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as ex:assert list(ex.map(build,jobs))==[i[-1] for i in jobs]
    print("PASS two fresh roots, 24 matched/shifted blocks")
