"""Rebuild disposable P31 startup beliefs in a controlled work root. Never rerun a policy."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from p26_score import RES,sha
import p31_inputs as spec
from p31_prepare import make

NAMES=[*spec.SPECS,"replica"]


def restore(job):
    x,d,b,c,t,u,key,j=job
    f=u/"cache"/f"{key}_{j:04d}.json"
    assert f.exists()==f.with_suffix(".npz").exists(),"incomplete existing cache pair"
    group="confirm" if key=="replica" else "control"
    manifest=json.loads((RES/f"p31_{group}.json").read_text())
    want=manifest["source"][j//32] if key=="replica" else manifest["inputs"][8*NAMES.index(key)+j//32]
    with patch.dict(spec.SPECS,replica=(31122103,1.65)):
        root=spec.where(t,u,key)
        assert (root/"bank"/f"fresh_{j:04d}.json").is_file(),"missing original simulated cohort"
        assert make(job)==j
    assert sha(f)==want,(key,j,"startup receipt changed")
    return key,j


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u"):p.add_argument(k,type=Path)
    p.add_argument("--group",nargs="+",choices=NAMES,default=NAMES)
    p.add_argument("--start",nargs="+",type=int,choices=range(0,256,32),default=list(range(0,256,32)))
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    keys=list(dict.fromkeys((name,j) for name in a.group for j in a.start))
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.u,k,j) for k,j in keys]
    with ProcessPoolExecutor(a.jobs) as pool:
        verified=list(pool.map(restore,tasks))
    assert verified==keys
    print("PASS restored startup blocks",len(keys))
