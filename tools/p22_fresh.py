"""New, paired offline L2 histories for P22. No fitting or model selection here."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse
import numpy as np
import json
import p19_bench as b
import p19_reference as r
from p19_inputs import visible
from p21_cache import native,predict,PS,SIG

SEED=22122001
VIEWS=("rotor","slow")
PARENTS=256


def fresh(root,start):
    # Same task / firmware balance and three friction laws as P19 dev.
    with patch.dict(b.SEEDS,dev=(SEED,PARENTS)):
        d=b.batch("dev",start)
    y=b.simulate(r.build(root,True),d,64)
    sensor={k:d[k] for k in ("key","u","plan","gain","ref")}
    sensor.update(b.sensors(d,y))
    sensor["feedback_step"]=np.array([[.0001]])
    target=y["y"][...,[4,2,3]]
    score=1000*np.sqrt(((target[...,0]-d["ref"][:,None])**2).mean(2))
    return sensor,dict(key=d["key"],theta=d["params"][:,PS],y=target.astype("f"),
                       ref=d["ref"],score=score)


def tag(start):
    files=[Path(__file__),Path(__file__).with_name("p19_inputs.py")]
    return dict(code={**r.code(),**SIG,**{p.name:b.digest(p) for p in files}},
                seed=SEED,start=start,steps=64,views=list(VIEWS),hardware=False)


def block(arg):
    root,start=arg
    file=root/"fresh"/f"batch_{start:04d}.npz"
    meta=file.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==dict(tag=tag(start),sha=b.digest(file))
        return start
    sensor,z=fresh(root,start)
    for view in VIEWS:
        x=visible(sensor,view)
        parts=[]
        for a in range(0,256,64):
            sl=slice(a,a+64)
            parts.append(predict(native(root),x["rx"][sl],x["plan"][sl],x["gain"][sl]))
        for k in parts[0]:
            z[view+"_"+k]=np.concatenate([v[k] for v in parts]).astype("f")
    np.testing.assert_array_equal(z["rotor_rx"][:,:,0],z["slow_rx"][:,:,0])
    assert (z["key"][:,0]==SEED).all()
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**z)
    file.with_suffix(".tmp").replace(file)
    b.store_json(meta,dict(tag=tag(start),sha=b.digest(file)))
    print("ready",start,flush=True)
    return start


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    (a.root/"fresh").mkdir(parents=True,exist_ok=True)
    r.build(a.root,True)
    native(a.root)
    starts=list(range(0,PARENTS,32))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        assert list(pool.map(block,[(a.root,j) for j in starts]))==starts
    print("PASS",SEED,PARENTS,VIEWS)
