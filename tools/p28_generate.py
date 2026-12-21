"""Generate registered P28 simulated roots with no dependence on new model choices."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import p26_repeat as rep
import p25_prepare as prep
import p26_core as core

SEEDS={"first":28122101,"repeat":28122103}


def worker(t):
    root,name,start=t
    rep.SEED=SEEDS[name]
    return rep.prepare((root/name,start))


def generate(root,n):
    assert not root.exists()
    tasks=[]
    for name in SEEDS:
        for v in rep.PANELS:
            part=root/name/v
            (part/"fresh").mkdir(parents=True)
            (part/"bank").mkdir()
            prep.f.r.build(part/"fresh",True)
            prep.pc.native(part/"fresh")
            prep.pc.native(part)
            core.library(part)
        tasks.extend((root,name,i) for i in range(0,256,32))
    with ProcessPoolExecutor(n) as pool:
        assert list(pool.map(worker,tasks))==[t[2] for t in tasks]
    print("PASS two paired P28 simulation roots")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dst",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    generate(a.dst,a.jobs)
