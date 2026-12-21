"""Independent matched simulation inputs; no device interfaces or sealed splits."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import p19_bench as sim
import p25_prepare as prep
import p26_repeat as gen
import p26_core as core
from p19_bench import digest

DESIGN=sim.design
SPECS={"light":(31122101,.65),"nominal":(31122101,1.),"heavy":(31122101,1.65),"shift":(31122102,1.65)}
OLD={"train1":30122105,"train2":30122106,"cal":30122107,"diagnosis":30122108}
CODE=digest(Path(__file__))


def design(name,i):
    d=DESIGN("dev",i)
    if name in SPECS:d["params"][:,4]*=SPECS[name][1]
    if name=="shift":
        d["mech"][0]=235.+i%19
        d["mech"][1]=.47+.002*(i%21)
        d["external"][277:339]+=(.23 if (i//4)%2 else -.23)
    return d


def where(t,u,key):
    if key in SPECS:
        core.ROOTS["fresh"]=SPECS[key][0]
        return u/"roots"/key/"dense"
    core.ROOTS["fresh"]=OLD[key]
    return {"train1":t/"roll","train2":t/"effort/roll","cal":t/"pair/check1",
            "diagnosis":t/"pair/check2"}[key]/"dense"


def truth(name,j):
    seed=SPECS[name][0] if name in SPECS else OLD[name]
    with patch.dict(sim.SEEDS,dev=(seed,256)),patch.object(sim,"design",lambda split,i:design(name,i)):
        return sim.batch("dev",j)


def worker(task):
    u,key,j=task
    gen.SEED=SPECS[key][0]
    with patch.object(sim,"design",lambda split,i:design(key,i)),patch.object(gen,"PANELS",("dense",)), \
         patch.dict(prep.SETUP,cohort31=key,setup31=CODE):
        return gen.prepare((u/"roots"/key,j))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("u",type=Path);p.add_argument("--jobs",type=int,default=7)
    a=p.parse_args()
    jobs=[]
    for key in SPECS:
        r=a.u/"roots"/key/"dense"
        (r/"fresh").mkdir(exist_ok=True,parents=True)
        (r/"bank").mkdir(exist_ok=True)
        prep.f.r.build(r/"fresh",True);prep.pc.native(r/"fresh");prep.pc.native(r);core.library(r)
        jobs.extend((a.u,key,i) for i in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as workers:
        assert list(workers.map(worker,jobs))==[k[-1] for k in jobs]
    print("PASS three matched load conditions and one shifted group")
