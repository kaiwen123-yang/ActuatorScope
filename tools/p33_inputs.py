"""Fresh P33 cohorts under the P31/P32 matched-load design."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import p32_inputs as prior
from p32_start import one
from p19_bench import digest

SPEC={"nominal":(33122101,1.),"heavy":(33122101,1.65),"shift":(33122102,1.65)}
ID=digest(Path(__file__))
PLAN=Path(__file__).parents[1]/"experiments/phase1/p33_protocol.md"


def make(task):
    x,d,b,c,t,z,k,j=task
    with patch.dict(prior.SPEC,SPEC,clear=True):
        with patch.dict(prior.source.prep.SETUP,setup33=ID):
            assert prior.build((z,k,j))==j
        return one(task)


def main(x,d,b,c,t,z,jobs):
    source=prior.source
    for k in SPEC:
        r=z/"roots"/k/"dense"
        (r/"fresh").mkdir(exist_ok=True,parents=True);(r/"bank").mkdir(exist_ok=True)
        source.prep.f.r.build(r/"fresh",True);source.prep.pc.native(r/"fresh");source.prep.pc.native(r);source.core.library(r)
    work=[(x,d,b,c,t,z,k,j) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(jobs) as pool:assert list(pool.map(make,work))==[v[-1] for v in work]
    print("PASS 512 new development parents, 24 blocks")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=7);a=p.parse_args()
    print(digest(PLAN))
    main(a.x,a.d,a.b,a.c,a.t,a.z,a.jobs)
