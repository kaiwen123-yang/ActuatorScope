"""Read-only checks on the public P31 releases and optional controlled inputs."""
import argparse,csv,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p26_score import sha,RES,ROOT
import p31_real_score as real
import p31_fork_score as forks
import p31_score as control
import p31_time_score as timing
import p31_confirm_score as confirm
import p31_clock_score as clock


def record(key):
    return json.loads((RES/f"p31_{key}.json").read_text(encoding="utf8"))


def public(source):
    assert sha(ROOT/"experiments/phase1/p31_protocol.md")=="9c0756b8b46df99181eef0a8e94b0f797af54d6bab746e65a8bbedb02d996556"
    real.public(source)
    real.ak()
    for module in (forks,control,timing,confirm,clock):module.score()
    with np.load(RES/"p31_confirm.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["choices"][:,:,2],z["choices"][:,:,5])
        np.testing.assert_array_equal(z["choices"][:,1:,1],z["choices"][:,1:,4])
        delta=(z["metrics"][:,:,2].astype(float)-z["metrics"][:,:,0]).reshape(2,3,256,8,9).mean(3)
        assert (delta[:,:,182,0]>0).all() and (delta.mean(1)[:,:,0].argmax(1)==182).all()
        print("Paired parent 182 differences",delta[:,:,182,:5].mean(1))
    files=list(RES.glob("p31_*.csv"));rows=0
    for f in files:
        with f.open(encoding="utf8",newline="") as stream:rows+=len(list(csv.DictReader(stream)))
    assert (len(files),rows)==(25,1999),(len(files),rows)
    print("PASS P31 public tables",len(files),rows)


def roots(t,u,all_cache):
    import p31_inputs as spec
    from p31_prepare import read
    control=record("control");confirm=record("confirm")
    initial=control["inputs"]+confirm["source"]
    required={("light",0),("nominal",0),("nominal",32),("heavy",0),("shift",0)}
    with patch.dict(spec.SPECS,replica=(31122103,1.65)):
        keys=list(spec.SPECS)
        seeds={**spec.OLD,**{k:v[0] for k,v in spec.SPECS.items()}}
        assert len(set(seeds.values()))==7
        pieces=0;cached=0
        for j in range(0,256,32):
            matched={}
            for name,seed in seeds.items():
                root=spec.where(t,u,name)
                a=root/"fresh"/f"batch_{j:04d}.npz"
                lab=a.with_name(f"labels_{j:04d}.npz")
                b=root/"bank"/f"fresh_{j:04d}.npz"
                m=json.loads(a.with_suffix(".json").read_text())
                assert sha(a)==m["sha"] and sha(lab)==m["target"] and m["cfg"]["seed"]==seed
                assert sha(b)==json.loads(b.with_suffix(".json").read_text())["sha"]
                with np.load(lab,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["key"],[[seed,i,h,v] for i in range(j,j+32)
                                                            for h in range(2) for v in range(4)])
                pieces+=1
                f=u/"cache"/f"{name}_{j:04d}.json"
                if name in keys:
                    assert m["cfg"]["cohort31"]==name and m["cfg"]["setup31"]==spec.CODE
                    if not f.exists():
                        assert not all_cache and (name,j) not in required and not f.with_suffix(".npz").exists()
                        continue
                    assert sha(f)==initial[8*keys.index(name)+j//32]
                assert json.loads(f.read_text())["cfg"]["history"]==sha(a.with_suffix(".json"))
                raw=read(u,name,j);cached+=1
                with np.load(a,allow_pickle=False) as z:np.testing.assert_array_equal(z["ref"],raw["reference"])
                np.testing.assert_allclose(raw["weights"].sum(-1),1.)
                if name in ("light","nominal","heavy"):matched[name]=raw
            if len(matched)==3:
                v=matched["nominal"]
                for name,scale in (("light",.65),("heavy",1.65)):
                    for k in ("mech","reference","external"):np.testing.assert_array_equal(matched[name][k],v[k])
                    p=v["truep"].copy();p[:,4]*=scale
                    np.testing.assert_array_equal(matched[name]["truep"],p)
        assert pieces==72 and (not all_cache or cached==72)
        print("PASS 7 root seeds, 1792 parents, 72 input blocks, startup cache checked",cached)


def private(x,b,c,t,u,all_cache):
    import torch
    from p30_features import models
    from p31_fit import load,packed,CODE,flatten,scores,configure
    from p31_data import data,OLD
    from p31_stream import Stream,policy
    from p31_prepare import read
    from p31_cadence import trace
    configure(5101)
    assert (x/"public/P11").is_dir() and (x/"public/NAD").exists()
    ak=json.loads((RES/"p29_ak.json").read_text())
    for k,h in ak["inputs"].items():
        f=b/"ak/P22"/k if k.endswith(".csv") else b/"ak"/k/"raw.log"
        assert sha(f)==h
    for k,h in ak["derived"].items():assert sha(b/"ak"/k/"events.csv")==h
    assert len(trace(b/"ak"))==9
    base=models(c)
    assert len(base)==3 and all(len(z)==2 for z in base)
    f=u/"private/policy.json"
    m=json.loads(f.read_text());pub=record("forks")
    assert all(v==pub[k] for k,v in m.items()) and m["code"]==CODE
    for name in ("control","confirm","clock"):assert sha(f)==record(name)["fitted"]
    for name in ("concurrent","after"):assert sha(f)==record(name)["weights"]
    assert m["inputs"]==[sha(u/"cache"/f"labels_{k}_{j:04d}.json") for k in OLD for j in range(0,256,32)]
    for key in OLD:
        v,a,y=flatten(data(u,key))
        assert v.shape==(6144,7,24) and y.shape==(6144,7,8) and np.isfinite(v).all() and np.isfinite(y).all()
        np.testing.assert_allclose(y[:,:,2],y[:,:,3]+2*y[:,:,4]+2*y[:,:,5]+10*y[:,:,6],rtol=3e-6,atol=1.e-5)
    assert key=="diagnosis"
    with np.load(RES/"p31_forks.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["targets"],y[:,:,[0,2]])
        np.testing.assert_array_equal(z["picks"][0,0],a)
        assert sum(r["steps"] for r in m["models"])==9216
        for r in m["models"]:
            net=load(u,r);assert packed(net).shape==(1763,)
            mode=r["mode"];sid=m["seeds"].index(r["seed"])
            idx,col={"three":(3,1),"one":(1,2),"blind":(5,3)}[mode]
            (p0,v0),(p,val)=scores(net,v,a,mode)
            np.testing.assert_allclose(val,z["estimates"][sid,col],atol=1.e-9)
            np.testing.assert_array_equal(np.where(val<r["cal"]["cut"],p,a),z["picks"][sid,idx])
    print("PASS AK60 raw sources, 6 P29 models, 9 heads and optimizers, 24576 states")
    roots(t,u,all_cache)
    raw=read(u,"nominal",0)
    belief=(raw["state"][0],raw["par"][0],raw["weights"][0,0])
    nets=policy(u,5101)
    with Stream(u,belief,raw["reference"][0],nets) as stream:
        try:stream.step(0)
        except ValueError:pass
        else:raise AssertionError("future observation")
        stream.step()
        stream.step(15,.04,1.)
        assert stream.values[2]==1
        stream.step(15,.04,1.)
        assert stream.values[2]==0
    with np.load(RES/"p31_control.npz",allow_pickle=False) as z:
        expected=z["choices"][1,0,3,0]
    with np.load(u/"private/replay_input.npz",allow_pickle=False) as z, \
         np.load(u/"private/replay_output.npz",allow_pickle=False) as out:
        np.testing.assert_array_equal(z["ref"],raw["reference"][0])
        np.testing.assert_array_equal(out["choices"],expected)
        assert out["values"].shape==(12,32) and np.isfinite(out["values"]).all()
        with Stream(u,belief,z["ref"],nets) as stream:
            for j,(tick,q,iq) in enumerate(z["arrivals"]):
                assert stream.step(int(tick),q,iq)==expected[j]
                np.testing.assert_allclose(stream.values,out["values"][j],atol=1e-6,rtol=1e-6)
    print("PASS 12 decisions, duplicate rejection and prefix isolation")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES)
    p.add_argument("--work",nargs=5,type=Path,metavar=("X","B","C","T","U"))
    p.add_argument("--all-cache",action="store_true")
    a=p.parse_args()
    if a.all_cache and not a.work:p.error("--all-cache requires --work")
    public(a.source)
    if a.work:private(*a.work,a.all_cache)
