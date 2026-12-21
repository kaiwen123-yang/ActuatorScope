"""Restore matched test caches from signed inputs and controlled models without retraining."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from p33_tables import sha,read
import p33_inputs as base
from p33_fresh import SPEC as REPEAT
from p33_models import block,clocks


def one(job):
    x,d,b,c,t,u,v,z,phase,k,j,src=job
    folder=z if phase=="initial" else z/"fresh"
    assert (folder/"roots"/k/"dense"/"bank"/f"fresh_{j:04d}.json").exists()
    index=8*list(base.SPEC).index(k)+j//32
    stem=folder/"cache"/f"{k}_{j:04d}.json"
    assert stem.exists()==stem.with_suffix(".npz").exists()
    key="gate" if phase=="initial" else "repeat"
    expected=read(key)["sources" if key=="gate" else "inputs"][index]
    with patch.dict(base.prior.SPEC,base.SPEC if key=="gate" else REPEAT,clear=True):
        assert base.one((x,d,b,c,t,folder,k,j))==j
    assert sha(stem)==expected
    if key=="gate":
        f=z/"cache"/f"trial_{k}_{j:04d}.json"
        assert f.exists()==f.with_suffix(".npz").exists()
        assert block((x,d,b,c,u,v,z,k,j,src))==j
        assert sha(f)==read("models")["inputs"][index]
    return phase,k,j


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u","v","z"):cli.add_argument(k,type=Path)
    cli.add_argument("--phase",nargs="+",choices=["initial","repeat"],default=["initial","repeat"])
    cli.add_argument("--group",nargs="+",choices=list(base.SPEC),default=list(base.SPEC))
    cli.add_argument("--start",nargs="+",type=int,choices=range(0,256,32),default=list(range(0,256,32)))
    cli.add_argument("--jobs",type=int,default=8)
    a=cli.parse_args()
    keys=list(dict.fromkeys((p,k,j) for p in a.phase for k in a.group for j in a.start))
    src=clocks(a.b,20)
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.u,a.v,a.z,p,k,j,src) for p,k,j in keys]
    with ProcessPoolExecutor(a.jobs) as pool:done=list(pool.map(one,tasks))
    assert done==keys
    print("PASS recovered P33 sets",len(done))
