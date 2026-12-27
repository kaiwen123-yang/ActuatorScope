"""Train the three unseen-axis folds and seal their results before the common evaluation."""
from base39 import *
from jobs39 import run,job
import omx39 as o


def graph():
    queued=[]
    for a,m,s in o.tasks():
        key=f"{a}_{m}_{s}"
        queued.append(key)
        yield job(key,["omx39.py",a,m,s],o.files(a,m,s),sources=[SRC/"omx_queue39.py"])
    yield job("lock",["omx39.py","lock"],[o.R/"locked.json"],deps=queued)


if __name__=="__main__":
    run("omx",graph(),dict(cpu=6,gpu=1),check="--check"in sys.argv)
