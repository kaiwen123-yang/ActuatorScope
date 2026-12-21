"""Recover selected test-only startup caches, validating against the original published digest."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from p32_start import one
from p32_belief import build,get,SPEC
from p32_tables import read,sha
from p32_replica import SPEC as ADD,design
from p32_inputs import source
from unittest.mock import patch


def recover(job):
    x,d,b,c,t,v,k,j=job
    assert (v/"roots"/k/"dense"/"bank"/f"fresh_{j:04d}.json").exists()
    for stem in (k,"belief_"+k):
        p=v/"cache"/f"{stem}_{j:04d}.npz"
        assert p.exists()==p.with_suffix(".json").exists()
    extra=k in ADD
    key="replica" if extra else "world"
    check=read(key)["inputs"][list(ADD if extra else SPEC).index(k)*8+j//32]
    with patch.dict(SPEC,ADD),patch.object(source,"design",design):
        assert one(job)==j and build(job)==j
    assert sha(v/"cache"/f"belief_{k}_{j:04d}.json")==check
    get(v,k,j)
    return k,j


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","v"):cli.add_argument(k,type=Path)
    cli.add_argument("--group",choices=[*SPEC,*ADD],default=[*SPEC,*ADD],nargs="+")
    cli.add_argument("--start",choices=range(0,256,32),default=list(range(0,256,32)),type=int,nargs="+")
    cli.add_argument("--jobs",type=int,default=6)
    a=cli.parse_args()
    keys=list(dict.fromkeys((k,j) for k in a.group for j in a.start))
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.v,k,j) for k,j in keys]
    with ProcessPoolExecutor(a.jobs) as ex:recovered=list(ex.map(recover,tasks))
    assert keys==recovered
    print("PASS recovered cache sets",len(keys))
