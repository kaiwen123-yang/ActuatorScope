"""P26 simulator inputs. Fixed training portion and a fresh development root. Never use sealed records."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse,json
import numpy as np
import p21_cache as pc
import p25_prepare as p
from p19_bench import digest,store_json

ROOTS={"train":19122001,"fresh":26122001}
VERSION=1

def training(args):
    w,root,j=args
    origin=w/"raw"/f"train_{j:04d}.npz"
    receipt=json.loads(origin.with_suffix(".json").read_text())
    assert receipt["root"]==ROOTS["train"] and receipt["levels"]==["L1","L2","L3b","L4a"]
    assert receipt["sha"]==digest(origin) and receipt["first"]==j and not receipt["hardware"]
    out=root/f"batch_{j:04d}.npz"
    labels=root/f"labels_{j:04d}.npz"
    cfg=dict(version=VERSION,source=receipt["sha"],sensor=pc.SIG,level="L2",start=j)
    if out.with_suffix(".json").exists():
        assert json.loads(out.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(out),target=digest(labels))
        return j
    with np.load(origin,allow_pickle=False) as f:
        key=f["key"]
        np.testing.assert_array_equal(key,[[19122001,id,h,v] for id in range(j,j+32) for h in range(2) for v in range(4)])
        rx=pc.observations(f["u"],f["counts"][:,1],f["fresh"])
        plan=f["plan"]; gain=f["gain"];ref=f["ref"]
        y=f["target"][:,1]
        theta=f["mechanism"]
        score=f["score"][:,1]
    n=len(rx)
    h=rx.copy(order="C")
    valid=h[:,:,4]==0
    h[:,:,1:][~valid]=0.
    h[:,:,4]=~valid
    a=np.empty((n,4,16)); x=np.empty((n,4,19)); wts=np.empty((n,4)); d=np.empty((n,11,480))
    lib=pc.native(root)
    assert h.dtype==np.float64
    assert lib.p21_prior(n,*(b.ctypes.data for b in (pc.BANK,h,a,x,wts,d)))==0
    rebuilt,_=p.reconstruct(lib,rx,a)
    np.testing.assert_array_equal(x,rebuilt)
    info,raw=pc.evidence(d,valid)
    # Compare the entire prior to pre-existing P21 L2 packed rows.
    for block in range(8):
        sl=slice(32*block,32*(block+1))
        with np.load(w/"cache"/f"train_{j:04d}_{block}.npz",allow_pickle=False) as g:
            for k,b in (("rx",rx),("params",a[:,:,pc.PS]),("weights",wts),("info",info)):
                np.testing.assert_array_equal(g[k][1::4],b[sl].astype("f"))
    np.savez_compressed(out,p=a,w=wts,rx=rx,info=info,raw_info=raw,plan=plan,gain=gain,ref=ref)
    np.savez_compressed(labels,y=y,theta=theta,score=score,key=key)
    store_json(out.with_suffix(".json"),dict(cfg=cfg,sha=digest(out),target=digest(labels)))
    print("train ready",j,flush=True)
    return j

def fresh(args):
    _,root,j=args
    with patch.object(p,"SEED",ROOTS["fresh"]),patch.dict(p.SETUP,seed=ROOTS["fresh"]):
        return p.part((root,j))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("p21",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("split",choices=tuple(ROOTS))
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--pilot",action="store_true")
    a=cli.parse_args()
    root=a.work/a.split
    root.mkdir(parents=True,exist_ok=True)
    pc.native(root)
    if a.split=="fresh":p.f.r.build(root,True)
    starts=list(range(0,32 if a.pilot else 1024 if a.split=="train" else 256,32))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        result=list(pool.map(training if a.split=="train" else fresh,[(a.p21,root,j) for j in starts]))
    assert result==starts
    print("PASS",a.split,len(starts),flush=True)
