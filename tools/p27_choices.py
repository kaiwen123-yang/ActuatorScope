"""Paired vote/joint changes and offline replay of largest gains and losses. No device access."""
from pathlib import Path
import argparse,json
import numpy as np
from p26_score import ROOT,RES,sha
from p27_cross_score import put
from p21_score import compare

REPORT=RES/"p27_choices.json"


def select():
    rows=[];examples=[]
    for code,key in (("new","results"),("follow","follow")):
        f=RES/f"p27_{key}.npz"
        m=json.loads(f.with_suffix(".json").read_text())
        assert sha(f)==m["sha"]
        a,b=[m["methods"].index(k) for k in ("joint","vote")]
        with np.load(f,allow_pickle=False) as z:
            ids=z["picks"]
            r=(z["individual"][...,1] if code=="new" else z["metrics"][...,4]).astype(float)
        for i,v in enumerate(("dense","coarse")):
            panel=code+"_"+v
            c=ids[i,:,a]!=ids[i,:,b]
            gap=r[i,:,a]-r[i,:,b]
            assert np.abs(gap[~c]).max()==0
            pairs=compare(panel,"joint","vote","regret",r[i,:,a].mean(0).reshape(256,8),
                          r[i,:,b].mean(0).reshape(256,8))
            worse=(gap>1.e-6).sum();better=(gap< -1.e-6).sum()
            rows.append(dict(panel=panel,parents=256,seed_histories=c.size,changed=c.sum(),rate=c.mean(),
                worse=worse,better=better,tied=c.sum()-worse-better,mean_changed=gap[c].mean(),
                mean_all=gap.mean(),lo=pairs["lo"],hi=pairs["hi"],worst=gap.max(),best=gap.min()))
            for kind,idx in (("loss",gap.argmax()),("gain",gap.argmin())):
                s,j=map(int,np.unravel_index(idx,gap.shape))
                examples.append(dict(panel=panel,kind=kind,seed=m["seeds"][s],history=j,parent=j//8,
                     vote=int(ids[i,s,b,j]),joint=int(ids[i,s,a,j]),gap=float(gap[s,j])))
    return rows,examples


def reproduce(x,d,examples):
    import torch
    import p26_core as core
    import p27_predict as engine
    from p19_bench import store_json
    from p27_direction import ROOTS
    torch.set_num_threads(1)
    scores=[]
    for case in examples:
        group,view=case["panel"].split("_")
        core.ROOTS["fresh"]=ROOTS[group]
        root=d/group/view
        start=case["parent"]//32*32
        pos=case["history"]-8*start
        f=root/"fresh"/f"batch_{start:04d}.npz"
        assert sha(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
        with np.load(f,allow_pickle=False) as z:sample={k:z[k][pos] for k in engine.KEYS}
        row=dict(case=case)
        for mode in ("vote","joint"):
            out=engine.predict(x,d,sample,*engine.get(x,d,mode,case["seed"]))
            assert case[mode]==int(out["index"])
            row[mode]=out["cost_mrad"].tolist()
        row["actual"]=core.labels(root,"fresh",start)["score"][pos].tolist()
        scores.append(row)
    assert not REPORT.exists()
    store_json(REPORT,dict(samples=scores,code=sha(Path(__file__)),
             predict=sha(ROOT/"tools/p27_predict.py"),hardware=False))


def check(write=False,work=None):
    rows,examples=select()
    if work:reproduce(*work,examples)
    m=json.loads(REPORT.read_text())
    assert not m["hardware"] and len(m["samples"])==8 and m["code"]==sha(Path(__file__))
    assert m["predict"]==sha(ROOT/"tools/p27_predict.py")
    costs=[]
    for case,r in zip(examples,m["samples"]):
        assert r["case"]==case
        v,j=case["vote"],case["joint"]
        assert np.argmin(r["vote"])==v and np.argmin(r["joint"])==j
        for key in ("vote","joint","actual"):
            assert len(r[key])==7 and np.isfinite(r[key]).all() and min(r[key])>=0
        np.testing.assert_allclose(r["actual"][j]-r["actual"][v],case["gap"],atol=3.e-5,rtol=1.e-6)
        costs.append(dict(**case,vote_predicts=r["vote"][j]-r["vote"][v],
                     joint_predicts=r["joint"][j]-r["joint"][v],best_actual=int(np.argmin(r["actual"]))))
    put("choices",rows,write);put("choice_cases",costs,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--replay",nargs=2,type=Path,metavar=("X","D"))
    a=p.parse_args();check(bool(a.replay),a.replay)
