"""Pack the independent MATLAB train waveforms and development replay for D57."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.io import loadmat
from p19_bench import ROOT, SEEDS, digest, sensors, require

LEVELS=("L1","L2","L3b","L4a")
MECHANISMS=(4,15,7,10,11,12)


def pack(root,work,split,offset,levels=LEVELS):
    original=root/split/f"{offset:04d}"
    dest=work/"raw"
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/f"{split}_{offset:04d}.npz"
    receipt=file.with_suffix(".json")
    with (ROOT/"results/p19_manifest.csv").open(encoding="utf8") as f:
        src=next(row for row in csv.DictReader(f) if row["split"]==split and int(row["first"])==offset)
    files=[work/"data"/split/f"{offset:04d}_{k}.mat" for k in levels]
    params=dict(root=SEEDS[split][0],split=split,first=offset,levels=list(levels),hardware=False,
                inputs=src["inputs"],labels=src["labels"],packer=digest(Path(__file__)),
                mat={x.name:digest(x) for x in files})
    if receipt.exists():
        require(json.loads(receipt.read_text())==dict(params,sha=digest(file)),"changed inputs")
        return
    for k in ("inputs","labels"):
        require(digest(original/(k+".mat"))==src[k],"P19 signature")
    d=loadmat(original/"inputs.mat")
    labels=loadmat(original/"labels.mat",variable_names=["params"])
    key=d["key"]
    require(key.shape==(256,4) and (key[:,0]==SEEDS[split][0]).all(),"group mismatch")
    assert len(set(map(tuple,key)))==256
    rows=[]
    for path,level in zip(files,levels):
        x=loadmat(path,variable_names=["key","target","score","motor","sample","complete","receipt","source"])
        np.testing.assert_array_equal(x["key"],key)
        require(x["complete"].item() and json.loads(str(x["receipt"].item()))["labels"]==src["labels"],"source")
        for name in ("p20_config","p20_sim","p21_export"):
            actual=x["source"][name][0,0].item()
            require(actual.replace("\r\n","\n")== (ROOT/"matlab"/(name+".m")).read_text(encoding="utf8"),"MATLAB source "+name)
        np.testing.assert_array_equal(x["sample"].ravel(),np.arange(1,201,5 if split=="train" else 1))
        # Restrict input transfer to a quantized motor-side record, never the hidden load angle.
        obs=np.zeros((256,240,3))
        obs[:,:,[0,2]]=x["motor"]
        sensed=sensors(d,{"h":obs})
        np.testing.assert_array_equal(d["fresh"][:,0],sensed["fresh"][:,0])
        if split=="dev":
            cost=1000*np.sqrt(((x["target"][...,0].astype(float)-d["ref"][:,None])**2).mean(2))
            np.testing.assert_allclose(cost,x["score"],rtol=0,atol=1e-4)
        rows.append((sensed["counts"][:,0],x["target"],x["score"]))
    counts,target,score=(np.stack(a,axis=1) for a in zip(*rows))
    require(np.isfinite(target).all() and np.isfinite(score).all(),"nonfinite score")
    out=dict(counts=counts,fresh=d["fresh"][:,0],u=d["u"],plan=d["plan"],gain=d["gain"],ref=d["ref"],
             key=key,target=target,score=score,mechanism=labels["params"][:,MECHANISMS])
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**out)
    file.with_suffix(".tmp").replace(file)
    receipt.write_text(json.dumps(dict(params,sha=digest(file)),indent=2,sort_keys=True)+"\n",
                       encoding="utf8",newline="\n")
    print(file.name,file.stat().st_size,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("--ready",action="store_true")
    args=cli.parse_args()
    for split in ("train","dev"):
        for offset in range(0,SEEDS[split][1],32):
            if args.ready and not all((args.work/"data"/split/f"{offset:04d}_{l}.mat").exists() for l in LEVELS):
                continue
            pack(args.root,args.work,split,offset)
