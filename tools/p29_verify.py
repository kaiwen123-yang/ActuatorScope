"""Read-only P29 integrated verifier. Public results need NumPy. Private checks also need PyTorch."""
from pathlib import Path
import csv,argparse,json
import numpy as np
from p26_score import sha,RES
import p29_prices_score as price
import p29_joint_score as joint
import p29_recheck_score as extra
import p29_real_score as real
import p29_audit as audit


def verify_public(source):
    real.public(source,False)
    real.ak(False)
    price.score()
    price.continuation()
    joint.score()
    extra.score()
    audit.audit()
    reports=list(RES.glob("p29_*.csv"));count=0
    for f in reports:
        with f.open(encoding="utf8",newline="") as stream:
            count+=len(list(csv.DictReader(stream)))
    assert (len(reports),count)==(23,2002),(len(reports),count)
    print("PASS public reports",len(reports),count)


def meta(key):
    return json.loads((RES/f"p29_{key}.json").read_text())


def verify_private(x,b,c):
    import torch
    from p29_fit import load
    from p29_bank import tag
    torch.set_num_threads(1)
    for rec in meta("joint")["models"]:
        cfg=rec["cfg"]
        name,s=cfg["mode"],cfg["seed"]
        net,r=load(c,name,s)
        assert r==rec
        f=c/"private/models"/f"{name}_{s}.state"
        assert sha(f)==rec["state"]
        state=torch.load(f,weights_only=True,map_location="cpu")
        assert state["cfg"]==cfg and state["step"]==1024 and state["curve"]==rec["curve"]
        old=net.state_dict()
        assert old.keys()==state["net"].keys() and all(
           torch.isfinite(v).all() and torch.equal(v,state["net"][k]) for k,v in old.items())
        assert all(int(z["step"])==1024 for z in state["opt"]["state"].values())
    print("PASS 21 terminal and optimizer states, 21504 updates")
    prior=dict(json.loads((RES/"p26_public_data.json").read_text())["fits"])
    for k in meta("public")["models"]:
        assert sha(x/"private/external_long/fits"/(k+".pt"))==prior[k]
    ac=meta("ak")
    for k,h in ac["inputs"].items():
        f=b/"ak/P22"/k if k.endswith(".csv") else b/"ak"/k/"raw.log"
        assert sha(f)==h
    for k,h in ac["derived"].items():assert sha(b/"ak"/k/"events.csv")==h
    print("PASS 66 public-panel model hashes, 5 AK60 inputs, 2 derived event tables")
    for panel in ["train"]+price.PANELS:
        if panel=="train":root=x;split="train"
        else:root=c/"new"/Path(*panel.split("_"));split="fresh"
        for j in range(0,1024 if panel=="train" else 256,32):
            f=c/"cache"/f"{panel}_{j:04d}.npz"
            rec=json.loads(f.with_suffix(".json").read_text())
            assert rec==dict(tag=tag(root,split,panel,j),sha=sha(f))
            if panel!="train":
                index=price.PANELS.index(panel)*8+j//32
                assert sha(f.with_suffix(".json"))==meta("joint")["banks_sha"][index]
    print("PASS 96 hypothesis shards")
    for phase,key in (("new","prices"),("more","recheck")):
        r=meta(key)
        for group,seed in r["roots"].items():
            for j in range(0,256,32):
                views=[]
                for view in (["dense","coarse"] if phase=="new" else ["dense"]):
                    root=c/phase/group/view
                    f=root/"fresh"/f"batch_{j:04d}.npz"
                    truth=f.with_name(f"labels_{j:04d}.npz")
                    info=json.loads(f.with_suffix(".json").read_text())
                    assert info["cfg"]["seed"]==seed and info["sha"]==sha(f) and sha(truth)==info["target"]
                    assert sha(f.with_suffix(".json")) in r["inputs"]
                    bank=root/"bank"/f"fresh_{j:04d}.npz"
                    assert sha(bank)==json.loads(bank.with_suffix(".json").read_text())["sha"]
                    with np.load(truth,allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["key"],[[seed,i,h,v] for i in range(j,j+32)
                                                                  for h in range(2) for v in range(4)])
                        views.append({k:z[k] for k in z.files})
                    with np.load(f,allow_pickle=False) as z:
                        if view=="coarse":assert ((z["rx"][:,:,4]==0.).sum(1)==12).all()
                        if group=="feedback":
                            assert (z["plan"][:,:,17:]==z["plan"][:,:1,17:]).all() and (z["gain"]==.35).all()
                if len(views)==2:
                    for k,v in views[0].items():np.testing.assert_array_equal(v,views[1][k])
    print("PASS 2048 independent simulated parents, paired main labels and common suffix law")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run with Python assertions enabled")
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,default=RES)
    p.add_argument("--work",type=Path,nargs=3,metavar=("X","B","C"))
    a=p.parse_args()
    verify_public(a.source)
    if a.work:verify_private(*a.work)
