"""Diagnostic only: periodic slots at 50 Hz, from V3 UI example, not a board default."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from p22_fresh import fresh,tag,b,PS,native,predict,visible


def block(args):
    root,start=args
    source=root/"fresh"/f"batch_{start:04d}.npz"
    dest=root/"hz50"/source.name
    h=b.digest(source)
    assert json.loads(source.with_suffix(".json").read_text())==dict(tag=tag(start),sha=h)
    sig=dict(code=b.digest(Path(__file__)),source=h)
    if dest.with_suffix(".json").exists():
        assert json.loads(dest.with_suffix(".json").read_text())==dict(sig=sig,sha=b.digest(dest))
        return start
    sensor,t=fresh(root,start)
    with np.load(source,allow_pickle=False) as f:
        for k,v in t.items():
            np.testing.assert_array_equal(v,f[k])
    x=visible(sensor,"slow")
    # A strict subset of the same valid epochs: 4,24,...,224 ms.
    ok=(np.arange(240)%20==4)
    assert (x["rx"][:,ok,4]==0).all()
    x["rx"][:,~ok,4]=1.
    x["rx"][:,~ok,1:3]=0.
    x["rx"][:,~ok,5]=0.
    # A stride-4 difference is not observable here. Recompute the same
    # zero-order-hold finite difference used by P19 on the retained rows.
    a=x["rx"][:,ok,1]
    x["rx"][:,ok,2]=1000*np.diff(a,axis=1,prepend=x["rx"][:,:1,0])
    parts=[]
    for j in range(0,256,64):
        sl=slice(j,j+64)
        parts.append(predict(native(root),x["rx"][sl].copy(),x["plan"][sl],x["gain"][sl]))
    z={k:np.concatenate([p[k] for p in parts]).astype("f") for k in parts[0]}
    assert np.isfinite(z["world"]).all()
    np.savez_compressed(dest,**z)
    b.store_json(dest.with_suffix(".json"),dict(sig=sig,sha=b.digest(dest)))
    print("PASS",start,flush=True)
    return start


if __name__=="__main__":
    root=Path(sys.argv[1])
    (root/"hz50").mkdir(exist_ok=True)
    starts=list(range(0,256,32))
    with ProcessPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(block,[(root,j) for j in starts]))==starts
