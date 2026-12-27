"""Freeze aligned rollouts behind a separate signed manifest, before computing new scores."""
from base39 import *
import replay_path39 as path
from jobs39 import job,run


def graph():
    static=[SRC/k for k in ("step_layer39.py","alias_predict39.py","alias_model39.py","replay_queue39.py")]
    ids=[]
    for tag in path.TEST:
        for seed in SEEDS:
            token=f"{tag}_{seed}"
            ids.append(token)
            yield job(token,["replay_path39.py",tag,seed],path.slots(tag,seed),pool="gpu",sources=static,
                inputs=[path.original.LOCK,OUT/"state/lawtest.report.json",path.B/"report/step_check.json",
                  path.slots(path.PILOT,6101)[-1],path.features.file(tag,seed),path.model.files("temporal",seed)[0]])
    yield job("lock",["replay_path39.py","lock"],[path.LOCK],deps=ids,sources=static)


if __name__=="__main__":
    run("replaypaths",graph(),dict(cpu=1,gpu=2),reserve=11000,check="--check"in sys.argv)
