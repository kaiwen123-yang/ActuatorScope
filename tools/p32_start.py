"""Build P31 reference beliefs for new P32 cohorts from history only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from p32_inputs import SPEC,setup
from p31_prepare import make


def one(job):
    with setup():return make(job)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","v"):cli.add_argument(k,type=Path)
    cli.add_argument("--jobs",type=int,default=6)
    a=cli.parse_args()
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.v,k,j) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:assert list(pool.map(one,tasks))==[t[-1] for t in tasks]
    print("PASS 24 belief blocks")
