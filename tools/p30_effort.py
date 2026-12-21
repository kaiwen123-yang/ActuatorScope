"""Secondary experiment on a distinct root. Candidate penalties use only simulated P11 forecasts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import argparse,subprocess,json,ctypes as ct
import numpy as np
import p30_roll as r
import p30_roll_input as inputs
from p19_bench import digest,store_json

SEED=30122106
SRC=Path(__file__).with_suffix(".cpp")
CODE={**r.CODE,Path(__file__).name:digest(Path(__file__)),SRC.name:digest(SRC)}
ARMS=[("reference",0,0,0),("once",0,0,1),("fixed",0,0,2),("iq2",0,2,5),
      ("cost2",0,2,4),("iq8",0,2,6),("cost20",0,20,4),("sat10",0,2,7),
      ("sat40",0,2,8),("both",0,2,9)]


def prepare(t):
    root=t/"effort/roll";d=root/"dense"
    (d/"fresh").mkdir(parents=True,exist_ok=True);(d/"bank").mkdir(exist_ok=True)
    inputs.p.f.r.build(d/"fresh",True);inputs.p.pc.native(d/"fresh");inputs.p.pc.native(d);inputs.core.library(d)
    with patch.object(inputs,"SEED",SEED),ProcessPoolExecutor(8) as workers:
        assert list(workers.map(inputs.make,[(root,j) for j in range(0,256,32)]))==list(range(0,256,32))


@lru_cache(None)
def engine(t):
    so=t/"effort.so"
    if not so.exists():
        subprocess.run(["g++",*r.sim.FLAGS,"-I",str(r.pc.HERE),str(SRC),"-o",str(so)],check=True)
        store_json(so.with_suffix(".json"),CODE)
    assert json.loads(so.with_suffix(".json").read_text())==CODE
    f=ct.CDLL(str(so.resolve())).effort30
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*10;f.restype=None
    return f


def run(job):
    with patch.multiple(r,engine=engine,SEED=SEED,HOLDS=(17,),ARMS=ARMS):
        return r.one(job)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--prepare",action="store_true");p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args()
    if a.prepare:prepare(a.t);raise SystemExit(0)
    t=a.t/"effort"
    engine(t)
    jobs=[(a.x,a.d,a.b,a.c,t,j,s,False) for s in range(3) for j in range(0,256,32)]
    test=(*jobs[0][:-1],True)
    val,idx=run(test)
    # Test unpenalized cases against the prior simulator on exactly the same histories.
    (t/"cache").mkdir(exist_ok=True)
    with patch.multiple(r,SEED=SEED,HOLDS=(17,)):
        old,picks=r.one(test)
    for k in (0,1,2,4,6):
        np.testing.assert_array_equal(idx[:,k],picks[:,k])
        np.testing.assert_allclose(val[:,k],old[:,k],atol=1.e-10)
    with ProcessPoolExecutor(a.jobs) as workers:rows=list(workers.map(run,jobs))
    values,actions=[np.stack([np.concatenate([v[k] for v in rows[j:j+8]],axis=2) for j in (0,8,16)]) for k in range(2)]
    out=a.t/"export/p30_effort.npz"
    assert not out.exists()
    np.savez_compressed(out,values=values.astype("f"),picks=actions)
    store_json(out.with_suffix(".json"),dict(sha=digest(out),code=CODE,seed=SEED,seeds=list(r.SEEDS),
        arms=[list(v) for v in ARMS],holds=[17],fields=r.FIELDS,hardware=False,
        plan=digest(SRC.parents[1]/"experiments/phase1/p30_effort_plan.md"),
        source=[digest(t/"roll/dense/fresh"/f"batch_{j:04d}.json") for j in range(0,256,32)]))
    print("PASS penalty comparisons",values.shape)
