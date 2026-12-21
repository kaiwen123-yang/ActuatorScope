"""Read-only P30 verification. Private rechecks do not require temporary feature caches."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from p26_score import sha,RES
import p30_score as policy
import p30_real_score as real
import p30_roll_score as roll
import p30_extra_score as extra


def receipt(k):
    return json.loads((RES/f"p30_{k}.json").read_text())


def public(source):
    real.public(source)
    real.ak()
    policy.score()
    roll.score("roll")
    roll.score("effort")
    extra.check_pair()
    extra.repeat()
    files=list(RES.glob("p30_*.csv"))
    n=0
    for f in files:
        with f.open(encoding="utf8",newline="") as fp:n+=len(list(csv.DictReader(fp)))
    assert (len(files),n)==(24,2202),(len(files),n)
    print("PASS P30 public tables",len(files),n)


def private(x,b,c,t):
    import torch
    from p30_head import load
    from p30_features import models
    torch.set_num_threads(1)
    nominal=models(c)
    assert len(nominal)==3 and all(len(v)==2 for v in nominal)
    m=receipt("policy")
    for s in m["seeds"]:
        nets=load(t,m,s)
        for module,mu,sd in nets.values():
            assert np.isfinite(mu).all() and (sd>0).all()
            assert all(torch.isfinite(v).all() for v in module.state_dict().values())
    fit=json.loads((t/"private/decision.json").read_text())
    assert all(v==m[k] for k,v in fit.items())
    assert sha(t/"private/pair.npz")==receipt("pair")["fitted"]
    with np.load(t/"private/pair.npz",allow_pickle=False) as z:
        assert z["params"].shape==(3,3,2,82) and np.isfinite(z["params"]).all()
        with np.load(RES/"p30_pair.npz",allow_pickle=False) as original:
            for k in ("alpha","sweep"):np.testing.assert_array_equal(z[k],original[k])
    print("PASS 9 learned heads, 9 paired fits and 6 frozen P29 models")
    prior=dict(json.loads((RES/"p26_public_data.json").read_text())["fits"])
    for k in receipt("public")["models"]:assert sha(x/"private/external_long/fits"/(k+".pt"))==prior[k]
    ak=json.loads((RES/"p29_ak.json").read_text())
    for k,h in ak["inputs"].items():
        f=b/"ak/P22"/k if k.endswith(".csv") else b/"ak"/k/"raw.log"
        assert sha(f)==h
    for group,h in ak["derived"].items():assert sha(b/"ak"/group/"events.csv")==h
    print("PASS AK60 sources and 66 panel models")
    roots=[(t/"new"/k,v,True) for k,v in m["roots"].items()]
    roots.extend([(t/"roll",30122105,False),(t/"effort/roll",30122106,False)])
    roots.extend((t/"pair"/k,v,False) for k,v in receipt("pair")["roots"].items())
    assert len({r[1] for r in roots})==8
    for folder,seed,paired in roots:
        for i in range(0,256,32):
            truth=[]
            for view in (("dense","coarse") if paired else ("dense",)):
                root=folder/view
                f=root/"fresh"/f"batch_{i:04d}.npz";lab=f.with_name(f"labels_{i:04d}.npz")
                m0=json.loads(f.with_suffix(".json").read_text())
                assert sha(f)==m0["sha"] and sha(lab)==m0["target"] and m0["cfg"]["seed"]==seed
                bank=root/"bank"/f"fresh_{i:04d}.npz"
                assert sha(bank)==json.loads(bank.with_suffix(".json").read_text())["sha"]
                if seed in (30122105,30122106):
                    key="roll" if seed==30122105 else "effort"
                    assert sha(f.with_suffix(".json"))==receipt(key)["source"][i//32]
                with np.load(lab,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["key"],[[seed,j,h,v] for j in range(i,i+32)
                                                          for h in range(2) for v in range(4)])
                    truth.append({k:z[k] for k in z.files})
                if view=="coarse":
                    with np.load(f,allow_pickle=False) as z:assert ((z["rx"][:,:,4]==0).sum(1)==12).all()
            if paired:
                for k,v in truth[0].items():np.testing.assert_array_equal(v,truth[1][k])
    print("PASS 8 simulation roots, 2048 parents and matched observations")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES);p.add_argument("--work",nargs=4,type=Path,metavar=("X","B","C","T"))
    args=p.parse_args()
    public(args.source)
    if args.work:private(*args.work)
