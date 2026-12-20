"""Verify raw inputs and the feature cache. The input dict has no targets or keys."""
from pathlib import Path
import argparse
import json
import numpy as np
from p19_bench import digest, require, store_json
from p21_pack import LEVELS
from p21_cache import SIG

FEATURES=("rx","info","raw_info","params","weights","world")
SPLITS={"train":(19122001,1024),"dev":(19122002,256)}


def assemble(root,split):
    seed,n=SPLITS[split]
    records=[]
    arrays={}
    count=0
    for start in range(0,n,32):
        key=f"{split}_{start:04d}"
        source=root/"raw"/(key+".npz")
        m=json.loads(source.with_suffix(".json").read_text())
        require(m["sha"]==digest(source) and m["first"]==start and m["root"]==seed and
                m["levels"]==list(LEVELS) and m["packer"]==SIG["p21_pack.py"],"raw identity")
        with np.load(source,allow_pickle=False) as f:
            expected=np.array([(seed,i,h,v) for i in range(start,start+32)
                               for h in range(2) for v in range(4)])
            np.testing.assert_array_equal(f["key"],expected)
            def tile(name):
                return np.repeat(f[name],4,0)
            y=f["target"].reshape(1024,7,-1,3)
            require(y.shape[2]==(40 if split=="train" else 200),"windows")
            local=dict(y=y,ref=tile("ref"),score=f["score"].reshape(1024,7),
                       theta=tile("mechanism"),plan=tile("plan"),gain=tile("gain"),key=tile("key"))
            raw_u=tile("u")
            if split=="dev":
                cost=np.sqrt(((y[...,0].astype(float)-local["ref"][:,None,:])**2).mean(2))*1000
                np.testing.assert_allclose(cost,local["score"],atol=.0001,rtol=0)
        checks=[]
        for j in range(8):
            path=root/"cache"/f"{key}_{j}.npz"
            rec=json.loads(path.with_suffix(".json").read_text())
            require(rec==dict(sig=SIG,key=key,block=j,sha=digest(path),source=m["sha"]),"cache identity")
            checks.append(rec["sha"])
            with np.load(path,allow_pickle=False) as z:
                chunk={k:z[k] for k in FEATURES}
            sl=slice(128*j,128*(j+1))
            np.testing.assert_array_equal(chunk["rx"][:,:,0],raw_u[sl].astype("f"))
            require(chunk["world"].shape==(128,4,7,y.shape[2],3),"forecast shape")
            chunk.update({k:v[sl] for k,v in local.items()})
            for k,v in chunk.items():
                if k not in arrays:
                    arrays[k]=np.empty((n*32,*v.shape[1:]),dtype=v.dtype)
                require(np.isfinite(v).all(),"nonfinite "+k)
                arrays[k][count:count+128]=v
            count+=128
        records.append(dict(start=start,raw=m["sha"],cache=checks))
    require(count==n*32,"incomplete")
    return arrays,records


def freeze(root):
    source={}
    splits={}
    seen=set()
    for name,(seed,n) in SPLITS.items():
        a,recs=assemble(root,name)
        source[name]=recs
        keys={a["rx"][i,:,0].tobytes() for i in range(0,len(a["rx"]),16)}
        require(len(keys)==2*n and not seen.intersection(keys),"duplicate sent histories")
        seen.update(keys)
        np.testing.assert_allclose(a["weights"].sum(-1),1,rtol=1e-6)
        splits[name]=dict(seed=seed,parents=n,histories=len(a["y"]),levels=list(LEVELS),
            mean_valid=float((a["rx"][:,:,4]==0).sum(1).mean()),
            zero_energy=(a["info"].sum(-1)<1e-9).sum(0).tolist(),
            median_info=np.median(a["info"].mean(2),axis=0).tolist())
        print(name,splits[name],flush=True)
        folder=root/"arrays"/name
        folder.mkdir(exist_ok=True,parents=True)
        for k,v in a.items():
            target=folder/(k+".npy")
            if target.exists():
                np.testing.assert_array_equal(np.load(target,mmap_mode="r"),v)
            else:
                with target.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream,v)
                target.with_suffix(".tmp").replace(target)
        del a
    receipt=dict(hardware=False,source=source,split=splits,features=SIG,
                 files={f.relative_to(root).as_posix():digest(f) for f in sorted((root/"arrays").glob("*/*.npy"))})
    path=root/"data.json"
    if path.exists():
        require(json.loads(path.read_text())==receipt,"dataset changed")
    else:
        store_json(path,receipt)
    print("frozen",digest(path))


def read(root,split,keys,check=True):
    meta=json.loads((root/"data.json").read_text())
    require(meta["features"]==SIG,"features changed")
    out={}
    for k in keys:
        rel=f"arrays/{split}/{k}.npy"
        if check:
            require(meta["files"][rel]==digest(root/rel),"array digest")
        out[k]=np.load(root/rel,mmap_mode="r",allow_pickle=False)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    freeze(parser.parse_args().root)
