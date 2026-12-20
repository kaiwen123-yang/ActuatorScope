"""Fresh matched histories for the registered dense/coarse repeat, same future labels."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import p25_prepare as p
import p26_core as core
from p19_inputs import visible
from p19_bench import digest

SEED=26122002
PANELS=("dense","coarse")


def sparse(sensor,unused):
    x=visible(sensor,"slow")
    ok=np.arange(240)%20==4
    z=x["rx"]
    assert (z[:,ok,4]==0).all()
    z[:,~ok,4]=1.
    z[:,~ok,1:3]=0.
    z[:,~ok,5]=0.
    z[:,ok,2]=1000*np.diff(z[:,ok,1],axis=1,prepend=z[:,:1,0])
    assert np.allclose(z[:,ok,6],np.deg2rad(.1))
    return x


def prepare(args):
    root,j=args
    core.ROOTS["fresh"]=SEED
    truth=None
    for view in PANELS:
        wd=root/view
        res=p.f.b.RES.copy()
        if view=="coarse":res[4]=np.deg2rad(.1)
        with patch.object(p,"SEED",SEED),patch.dict(p.SETUP,seed=SEED,view=view,repeat=digest(Path(__file__))), \
             patch.object(p.f.b,"RES",res),patch("p19_inputs.RES",res), \
             patch.object(p.f,"visible",visible if view=="dense" else sparse):
            p.part((wd/"fresh",j))
        core.prepare((wd,"fresh",j))
        b=core.labels(wd,"fresh",j)
        if truth is not None:
            for k in b:np.testing.assert_array_equal(b[k],truth[k])
        truth=b
    print("PASS same targets",j,flush=True)
    return j


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("dir",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    a=cli.parse_args()
    for view in PANELS:
        wd=a.dir/view
        (wd/"bank").mkdir(parents=True,exist_ok=True)
        (wd/"fresh").mkdir(parents=True,exist_ok=True)
        p.f.r.build(wd/"fresh",True)
        p.pc.native(wd/"fresh")
        p.pc.native(wd)
        core.library(wd)
    starts=list(range(0,256,32))
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(prepare,[(a.dir,j) for j in starts]))==starts
    print("PASS two paired views, 256 parents, 26122002")
