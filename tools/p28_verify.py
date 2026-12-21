"""Read-only P28 result verification. --work checks private fit receipts and paired simulation inputs."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from p26_score import RES,sha
import p28_external_score as external
import p28_ak_score as ak
import p28_reduce_score as reduction
import p28_score as actions
import p28_follow_score as follow


def get(name):
    return json.loads((RES/f"p28_{name}.json").read_text())


def public(src):
    external.waves(False)
    external.public(src,False)
    ak.check(False)
    actions.evaluate(False)
    follow.confirm(False)
    follow.extra(False)
    reduction.score(False)
    files=list(RES.glob("p28_*.csv"))
    n=0
    for f in files:
        with f.open(encoding="utf8",newline="") as inp:n+=len(list(csv.DictReader(inp)))
    assert len(files)==21 and n==1465,(len(files),n)
    print("PASS public reports",len(files),"tables",n,"rows")


def private(b):
    import torch
    torch.set_num_threads(1)
    steps=0
    seen=set()
    def weights(file,rec,n):
        nonlocal steps
        assert file not in seen
        seen.add(file)
        assert sha(file)==rec["sha"]
        model=torch.load(file,weights_only=True,map_location="cpu")
        if "net" in model:model=model["net"]
        assert model and all(torch.isfinite(t).all() for t in model.values())
        steps+=n
        return model
    for rec in get("public")["models"]:
        file=b/"private/public"/(rec["tag"]+".pt")
        assert json.loads(file.with_suffix(".json").read_text())==rec
        weights(file,rec,1000)
    for rec in get("world")["models"]:
        cfg=rec["cfg"]
        file=b/"private/fit"/f"{cfg['task']}_{cfg['seed']}.pt"
        assert json.loads(file.with_suffix(".json").read_text())==rec
        model=weights(file,rec,1024)
        state=file.with_suffix(".state")
        assert sha(state)==rec["resume"]
        bank=torch.load(state,weights_only=True,map_location="cpu")
        assert bank["step"]==1024 and bank["trace"]==rec["trace"] and bank["cfg"]==cfg
        assert model.keys()==bank["net"].keys() and all(torch.equal(model[k],bank["net"][k]) for k in model)
    for rec in get("value")["models"]:
        weights(b/"private/value"/f"{rec['seed']}_{int(rec['without_sensitivity'])}.pt",rec,768)
    for rec in get("extension")["models"]:
        file=b/"private/extension"/f"{rec['name']}_{rec['seed']}.pt"
        assert json.loads(file.with_suffix(".json").read_text())==rec
        weights(file,rec,256)
    assert (len(seen),steps)==(426,418272)
    print("PASS",len(seen),"trained files,",steps,"incremental updates and 15 optimizer states")
    for panel,h in get("world")["risk"].items():assert sha(b/"cache"/f"risk_{panel}.npz")==h
    for f in (b/"cache").glob("*_????.npz"):
        if not f.stem.startswith("risk_"):
            assert sha(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
    assert len([f for f in (b/"cache").glob("*_????.npz") if not f.stem.startswith("risk_")])==96
    for phase,roots in (("new",{"first":28122101,"repeat":28122103}),("confirm",{"extra1":28122104,"extra2":28122105})):
        for k,seed in roots.items():
            for j in range(0,256,32):
                targets=[]
                for v in ("dense","coarse"):
                    root=b/phase/k/v
                    path=root/"fresh"/f"batch_{j:04d}.npz"
                    lab=path.with_name(f"labels_{j:04d}.npz")
                    m=json.loads(path.with_suffix(".json").read_text())
                    assert m["cfg"]["seed"]==seed and m["sha"]==sha(path) and m["target"]==sha(lab)
                    with np.load(lab,allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["key"],[[seed,i,h,t] for i in range(j,j+32)
                                                                 for h in range(2) for t in range(4)])
                        targets.append({name:z[name] for name in z.files})
                    if v=="coarse":
                        with np.load(path,allow_pickle=False) as z:
                            assert ((z["rx"][:,:,4]==0.).sum(1)==12).all()
                for name,values in targets[0].items():np.testing.assert_array_equal(values,targets[1][name])
    for group,h in get("ak")["inputs"].items():
        file=b/"ak/P22"/group if group.endswith(".csv") else b/"ak"/group/"raw.log"
        assert sha(file)==h
    print("PASS 1024 paired simulation parents, 96 input banks and 5 AK60 source hashes")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Python assertions must be enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES)
    p.add_argument("--work",type=Path)
    a=p.parse_args()
    public(a.source)
    if a.work:private(a.work)
