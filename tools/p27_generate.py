"""A new pair of matched P19 development views. No dependence on training or scoring."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import p26_repeat as r
import p26_core as core
import p25_prepare as p

SEED=27122101


def build(task):
    r.SEED=SEED
    return r.prepare(task)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    a=cli.parse_args()
    for tag in r.PANELS:
        q=a.work/tag
        (q/"fresh").mkdir(exist_ok=True,parents=True)
        (q/"bank").mkdir(exist_ok=True)
        p.f.r.build(q/"fresh",True)
        p.pc.native(q/"fresh")
        p.pc.native(q)
        core.library(q)
    jobs=list(range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(build,[(a.work,t) for t in jobs]))==jobs
    print("PASS new paired development histories",SEED)
