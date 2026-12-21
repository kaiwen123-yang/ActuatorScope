"""Read-only public numeric verification and optional D57 controlled source verification."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from p32_tables import sha,read,RES,ROOT,SEEDS
import p32_real_score as real
import p32_train_score as train
import p32_score as roll
import p32_time_score as timing
import p32_replica_score as replica
import p32_first_score as first


def public(source):
    plans={"protocol":"a1a24d2acc7f7cf770c6e2e37f5dcc889f58c3e350251c7f743a8a3cafb021bb",
           "extra_plan":"d47a1c84e999c19c3331c6e76cd2d92e835948cb1273601c92dca7cdaacc7ea6",
           "replica_plan":"e8cca2f8081ab6ea33d6755eda2d9a55f8879b5aee6a1cdb97a2b7b2bee3c171"}
    for k,v in plans.items():assert sha(ROOT/"experiments/phase1"/f"p32_{k}.md")==v
    real.score(source)
    train.world();train.fork()
    roll.summarize();timing.score();replica.score();first.score()
    files=list(RES.glob("p32_*.csv"));count=0
    for f in files:
        with f.open(encoding="utf8",newline="") as s:count+=sum(1 for _ in csv.DictReader(s))
    assert (len(files),count)==(23,3519),(len(files),count)
    print("PASS P32 public tables",len(files),count)


def roots(v,full):
    from p32_inputs import SPEC,ID
    from p32_replica import SPEC as ADD
    from p32_belief import get
    from p31_prepare import read as initial
    used=set();checked=0;n=0
    for category,cohorts in (("world",SPEC),("replica",ADD)):
        manifest=read(category)
        for j in range(0,256,32):
            available={}
            for i,(name,(seed,scale)) in enumerate(cohorts.items()):
                used.add(seed)
                root=v/"roots"/name/"dense"
                f=root/"fresh"/f"batch_{j:04d}.npz";lab=f.with_name(f"labels_{j:04d}.npz")
                bank=root/"bank"/f"fresh_{j:04d}.npz"
                m=json.loads(f.with_suffix(".json").read_text());r=m["cfg"]
                assert (r["seed"],r["steps"],r["view"],r["cohort31"],r["setup32"])==(seed,64,"dense",name,ID)
                if category=="replica":assert r["replica32"]==sha(ROOT/"tools/p32_replica.py")
                assert sha(f)==m["sha"] and sha(lab)==m["target"]
                b=json.loads(bank.with_suffix(".json").read_text())
                assert b["setup"]["source"]==m["sha"] and b["sha"]==sha(bank)
                with np.load(lab,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["key"],[[seed,q,l,w] for q in range(j,j+32)
                                                 for l in range(2) for w in range(4)])
                n+=1
                meta=v/"cache"/f"belief_{name}_{j:04d}.json"
                p=v/"cache"/f"{name}_{j:04d}.json"
                if not meta.exists():
                    assert not full and (name,j)!=("nominal",0)
                    assert not any(q.exists() for q in (meta.with_suffix(".npz"),p,p.with_suffix(".npz")))
                    continue
                assert sha(meta)==manifest["inputs"][8*i+j//32]
                assert json.loads(p.read_text())["cfg"]["history"]==sha(f.with_suffix(".json"))
                a=initial(v,name,j);d=get(v,name,j)
                assert np.isfinite(d["state"]).all() and np.isfinite(d["par"]).all()
                np.testing.assert_allclose(d["weights"].sum(-1),1.)
                with np.load(f,allow_pickle=False) as z:np.testing.assert_array_equal(z["ref"],a["reference"])
                available[i]=a
                checked+=1
            if 0 in available and 1 in available:
                a=available[0];h=available[1]
                for k in ("external","reference","mech"):np.testing.assert_array_equal(a[k],h[k])
                p=a["truep"].copy();p[:,4]*=1.65
                np.testing.assert_array_equal(p,h["truep"])
    assert used==set(range(32122101,32122105)) and n==48 and (checked==48 or not full)
    print("PASS 4 distinct new roots, 1024 independent parents, 48 simulation blocks, startup pairs",checked)


def private(b,c,u,v,full):
    import torch
    from p32_fit import load,configure
    from p32_value import dataset,packed,load as head,OLD
    from p32_engine import check
    from p32_fork import clocks
    configure(SEEDS[0])
    rec=read("world");values=read("fork")
    assert json.loads((v/"private/worlds.json").read_text())==rec["models"]
    for r in rec["models"]:
        model=load(c,v,r["mode"],r["seed"])
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert (model.mechanical.weight.norm().item()>0)==(r["mode"]=="joint")
    for r in values["models"]:packed(head(v,r))
    assert len(values["models"])==9
    x,a,y,p,sig=dataset(v,u,OLD)
    assert len(a)==16384 and sig==values["sources"] and np.isfinite(x).all()
    with np.load(RES/"p32_fork.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(a[-4096:],z["base"])
        np.testing.assert_array_equal(y[-4096:],z["labels"])
    print("PASS six world updates, nine value heads, optimizers and 114688 suffixes")
    ak=json.loads((RES/"p29_ak.json").read_text())
    for k,h in ak["inputs"].items():
        f=b/"ak/P22"/k if k.endswith(".csv") else b/"ak"/k/"raw.log"
        assert sha(f)==h
    for h in (17,20):
        with np.load(RES/f"p32_due{h}.npz",allow_pickle=False) as z:np.testing.assert_array_equal(z["source"],clocks(b,h))
    print("PASS raw AK60 hashes and source ticks")
    roots(v,full)
    check(u,v)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES)
    p.add_argument("--work",type=Path,nargs=4,metavar=("B","C","U","V"))
    p.add_argument("--all-cache",action="store_true")
    a=p.parse_args()
    if a.all_cache and not a.work:p.error("Provide --work to verify caches")
    public(a.source)
    if a.work:private(*a.work,a.all_cache)
