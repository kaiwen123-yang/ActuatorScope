"""Pure NumPy public recheck with optional controlled inputs and online reader parity."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from p33_tables import RES,ROOT,sha,read,receipt,LOADS
import p33_model_score as physical
import p33_feedback_score as feedback
import p33_state_score as trace
import p33_gate_score as gate
import p33_time_score as timing


def public(source):
    plans={"protocol":"25025159ab08d280ef5b8dea47cfc7e04deda90f0fcd5180535cf8380a2ae2bd",
           "budget_plan":"b1b13fc4f5a9b5e647ac76f229b40039a66a9027b57077032a521bd75cab5c74",
           "repeat_plan":"0b099550720a758b9ed0424dd60144cbf59057cea852167535743ca3df7250bc"}
    for k,v in plans.items():assert sha(ROOT/f"experiments/phase1/p33_{k}.md")==v
    physical.audit();physical.models()
    trace.trace();trace.rank()
    gate.gate();gate.observer()
    timing.score()
    feedback.score(source)
    rec=read("replay")
    assert not rec["hardware"] and all(sha(RES/f"p33_{k}.json")==v for k,v in rec["inputs"].items())
    r=np.asarray(rec["rows"]);assert r.shape==(144,4) and (r[:,0]==256).all() and r[:,3].max()<1e-8
    m,x=receipt("gate");_,y=receipt("repeat");_,cfg=gate.selections(m)
    rows=[]
    for data in (x,y):
        for i in range(-3,0):
            for sid,cut in enumerate(cfg["cuts"]):
                for j in range(0,2048,256):
                    on=data["on"][i,sid,j:j+256];score=data["scores"][i,sid,j:j+256]
                    rows.append([on.sum(),(on&(score<cut)).sum()])
    np.testing.assert_array_equal(rows,r[:,1:3])
    print("PASS streamed decisions",r[:,:3].sum(0),r[:,3].max())
    files=list(RES.glob("p33_*.csv"));count=0
    for f in files:
        with f.open(encoding="utf8",newline="") as stream:count+=sum(1 for _ in csv.DictReader(stream))
    assert (len(files),count)==(27,2215),(len(files),count)
    print("PASS P33 public tables",len(files),count)


def roots(z,full):
    from p33_inputs import ID,SPEC
    from p33_fresh import SPEC as REPEAT
    from p33_models import get
    from p31_prepare import read as initial
    checked=0;trials=0;n=0
    for folder,groups,key in ((z,SPEC,"gate"),(z/"fresh",REPEAT,"repeat")):
        signs=read(key)["sources" if key=="gate" else "inputs"]
        for j in range(0,256,32):
            prows=[]
            for i,k in enumerate(LOADS):
                idx=8*i+j//32
                root=folder/"roots"/k/"dense"
                seed=groups[k][0]
                f=root/"fresh"/f"batch_{j:04d}.npz";lab=f.with_name(f"labels_{j:04d}.npz")
                meta=json.loads(f.with_suffix(".json").read_text());a=meta["cfg"]
                assert sha(f)==meta["sha"] and sha(lab)==meta["target"]
                assert (a["seed"],a["steps"],a["setup33"],a["cohort31"])==(seed,64,ID,k)
                bank=root/"bank"/f"fresh_{j:04d}.npz"
                r=json.loads(bank.with_suffix(".json").read_text())
                assert r["sha"]==sha(bank) and r["setup"]["source"]==meta["sha"]
                with np.load(lab,allow_pickle=False) as h:
                    np.testing.assert_array_equal(h["key"],[[seed,b,w,g] for b in range(j,j+32) for w in range(2) for g in range(4)])
                n+=1
                p=folder/"cache"/f"{k}_{j:04d}.json";trial=folder/"cache"/f"trial_{k}_{j:04d}.json"
                if not p.exists():
                    assert not full and (folder,k,j)!=(z,"nominal",0) and not p.with_suffix(".npz").exists()
                    assert not trial.exists() and not trial.with_suffix(".npz").exists()
                    continue
                assert sha(p)==signs[idx] and json.loads(p.read_text())["cfg"]["history"]==sha(f.with_suffix(".json"))
                raw=initial(folder,k,j)
                prows.append(raw);checked+=1
                if key=="gate":
                    assert read("models")["inputs"][idx]==sha(trial)
                    w,step=get(z,k,j,("weights","steps"))
                    assert np.isfinite(step).all() and not step[0].any() and not step[2,...,3:].any() and not step[3,...,:3].any()
                    np.testing.assert_allclose(w.sum(-1),1.);trials+=1
            if len(prows)==3:
                b,h,_=prows
                for k in ("reference","mech","external"):np.testing.assert_array_equal(b[k],h[k])
                a=b["truep"].copy();a[:,4]*=1.65
                np.testing.assert_array_equal(a,h["truep"])
    assert n==48 and (not full or (checked,trials)==(48,24))
    print("PASS 1024 new independent parents",n,"simulation blocks",checked,"initializations",trials,"model caches")


def private(b,c,u,v,z,full):
    import torch
    import p33_fit as fit
    import p33_risk as risk
    from p33_timing import collect,checks
    from p33_propose import data,OLD
    from p32_fork import clocks
    fit.configure(5101)
    models=read("models")["models"]
    assert json.loads((z/"private/worlds.json").read_text())==models
    for r in models:
        model=fit.load(c,z,r["mode"],r["seed"])
        assert all(torch.isfinite(t).all() for t in model.parameters())
    m,test=receipt("gate")
    assert sha(z/"private/gate.json")==m["lock"]
    for k,val in json.loads((z/"private/gate.json").read_text()).items():assert val==m[k]
    sources=[]
    for i,k in enumerate(OLD):
        x,sig=data(z,u,k);sources.extend(sig)
        if i<2:continue
        for field in ("metrics","on","actions","tick"):np.testing.assert_array_equal(x[field],test[field][i-2])
        np.testing.assert_allclose(risk.scores(z,m["models"],x),test["scores"][i-2],atol=1.e-10)
    assert sources==m["inputs"]
    print("PASS 9 world models and 3 veto models with optimizer states, 32 proposal batches")
    old=json.loads((RES/"p29_ak.json").read_text())
    for k,digest in old["inputs"].items():
        p=b/"ak/P22"/k if k.endswith(".csv") else b/"ak"/k/"raw.log"
        assert sha(p)==digest
    with np.load(RES/"p33_models.npz",allow_pickle=False) as h:np.testing.assert_array_equal(h["src"],clocks(b,20))
    print("PASS AK60 source digests and arrival clocks")
    roots(z,full)
    checks(z,collect(z,b,u,v))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,default=RES)
    cli.add_argument("--work",nargs=5,type=Path,metavar=("B","C","U","V","Z"))
    cli.add_argument("--all-cache",action="store_true")
    a=cli.parse_args()
    if a.all_cache and not a.work:cli.error("Provide --work to verify caches")
    public(a.source)
    if a.work:private(*a.work,a.all_cache)
