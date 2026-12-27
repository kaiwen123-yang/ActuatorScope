"""Lock independent reference trajectories before loading any comparison outcomes."""
from base39 import *
from jobs39 import job,run
import noise_rank39 as rank

STATIC=[SRC/n for n in ("noise_queue39.py","noise_rank39.py","coupling39.py","coupling_score39.py",
                        "loop39.py","online39.py","control_score39.py")]


def reference():
    for name in rank.LOOP:
        yield job(name,["noise_rank39.py",name],rank.paths(name),sources=STATIC,
             inputs=[OUT/"state/closed.report.json",rank.R/"noise_pilot.json",rank.ex.closed.data.files(name)[-1]])
    yield job("seal",["noise_rank39.py","lock"],[rank.REGISTRY],deps=rank.LOOP,sources=STATIC)


def totals():
    yield job("results",["noise_rank39.py","score"],
          [rank.R/("noise_"+name)for name in ("cells.csv","summary.csv","components.csv","check.json")],
          sources=STATIC,inputs=[rank.REGISTRY,OUT/"state/noisefloor.report.json",OUT/"state/coupling.report.json"])


if __name__=="__main__":
    name=sys.argv[1]
    assert name in ("base","report")
    root,work=("noisefloor",reference)if name=="base"else ("noisetotals",totals)
    run(root,work(),dict(cpu=4,gpu=1),check="--check"in sys.argv)
