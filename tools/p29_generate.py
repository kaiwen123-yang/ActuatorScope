"""Disjoint P29 development cohorts. No sealed data and no device interface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import p19_bench as sim
import p25_prepare as prep
import p26_repeat as rep
import p26_core as core
from p19_bench import digest

ROOTS={"main":29122101,"rep":29122102,"shift":29122103,"feedback":29122104}
BASE=sim.design
CODE=digest(Path(__file__))


def scenario(group,pid):
    z=BASE("dev",pid)
    if group=="shift":
        # Different probe shapes and transmission coefficients; never read held-out labels.
        t=np.arange(200)
        z["plan"]=z["plan"].copy()
        for j in range(3):
            onset=12+39*j
            theta=np.clip((t-onset)/61.,0.,1.)
            pulse=.062*np.sin(np.pi*theta)**2*np.cos(2.*np.pi*theta)
            z["plan"][2*j+1]=z["plan"][0]+pulse
            z["plan"][2*j+2]=z["plan"][0]-pulse
        z["gain"][:]=0.
        z["mech"][0]=235.+pid%19
        z["mech"][1]=.47+.002*(pid%21)
    if group=="feedback":
        z["plan"]=np.repeat(z["plan"][:1],7,axis=0)
        z["plan"][:,:17]+=np.array([0.,-.024,.024,-.055,.055,-.094,.094])[:,None]
        z["gain"][:]=.35
        assert np.var(z["plan"][:,0])>0 and (z["plan"][:,17:]==z["plan"][:1,17:]).all()
        assert np.unique(z["gain"]).size==1 and np.max(np.abs(z["plan"]))<.34
    return z


def worker(task):
    path,group,j=task
    rep.SEED=ROOTS[group]
    def design(split,pid):
        assert split=="dev"
        return scenario(group,pid)
    with patch.object(sim,"design",design),patch.dict(prep.SETUP,change29=CODE,group29=group):
        return rep.prepare((path/group,j))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path);cli.add_argument("--jobs",type=int,default=8)
    a=cli.parse_args()
    for group in ROOTS:
        with patch.dict(sim.SEEDS,dev=(ROOTS[group],256)):
            for j in range(256):scenario(group,j)
    tasks=[]
    for group in ROOTS:
        for v in rep.PANELS:
            part=a.root/group/v
            (part/"fresh").mkdir(parents=True,exist_ok=True)
            (part/"bank").mkdir(exist_ok=True)
            prep.f.r.build(part/"fresh",True)
            prep.pc.native(part/"fresh")
            prep.pc.native(part)
            core.library(part)
        tasks.extend((a.root,group,j) for j in range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(worker,tasks))==[t[2] for t in tasks]
    print("PASS four P29 paired cohorts")
