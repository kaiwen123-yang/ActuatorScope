"""Fresh simulated cohorts after P28 primary analysis, without changing P28 inputs."""
from pathlib import Path
import argparse
import p28_generate as gen

SEEDS={"extra1":28122104,"extra2":28122105}


def one(t):
    root,name,j=t
    gen.rep.SEED=SEEDS[name]
    return gen.rep.prepare((root/name,j))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("b",type=Path)
    cli.add_argument("--jobs",type=int,default=6)
    a=cli.parse_args()
    gen.SEEDS=SEEDS
    gen.worker=one
    gen.generate(a.b/"confirm",a.jobs)
