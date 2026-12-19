"""P16-A/B. NumPy-only scoring of already opened simulation results. No policy tuning."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from p15_tables import OUT, hash_file, intervals
from p16_tables import table
from p16_pools import PANELS, NAMES, CONDITIONS, SIZES, pool, decompose, components

BASE = Path(__file__).parent
MODELS = list(dict.fromkeys([k if i<2 else k.rsplit("_",1)[0] for i,k in enumerate(NAMES)]))
GROUPS = {k:[j for j,v in enumerate(NAMES) if v==k or v.startswith(k+"_")] for k in MODELS}
assert [len(a) for a in GROUPS.values()] == [1,1]+[3]*6


def average(data):
    return np.stack([data[j].mean(0) for j in GROUPS.values()])


def sets(n):
    for task in range(5):
        ids = np.arange(n)
        if task:
            ids = ids[ids%4==task-1]
        yield task, (ids[:,None]*8+np.arange(8)).ravel()


def paired(scores, task, panel, refs):
    # Input [model, history, metric], after selecting each seed's action separately.
    delta = np.stack([scores[MODELS.index(a)]-scores[MODELS.index(b)] for a,b in refs],1)
    x = delta.reshape(-1,8,*delta.shape[1:]).mean(1)
    low, high = intervals(x)
    for j,(a,b) in enumerate(refs):
        for i in range(x.shape[2]):
            z = x[:,j,i]
            leave = (z.sum()-z)/(len(z)-1)
            yield i,dict(panel=panel,task=task,model=a,control=b,parents=len(z),mean=z.mean(),
                         low95=low[j,i],high95=high[j,i],better=int((z< -1e-8).sum()),
                         worse=int((z>1e-8).sum()),loo_min=leave.min(),loo_max=leave.max())


def comparisons():
    for s in SIZES:
        target = f"eight_{s}_fork"
        for ref in ("gn4","signed",f"eight_{s}_plain",f"eight_{s}_gru"):
            yield target,ref
    yield "eight_14400k_fork","eight_1440k_fork"


def source(panel):
    root,n = PANELS[panel]
    archive = OUT/f"p15_depth_{panel}.npz"
    data = OUT/f"p16_pools_{panel}.npz"
    rec = json.loads(data.with_suffix(".json").read_text())
    assert rec["panel"]==panel and not rec["hardware"] and not rec["trained"]
    assert rec["source"]==hash_file(archive) and rec["digest"]==hash_file(data)
    assert rec["lock"]==hash_file(OUT/"p15_depth_receipt.json")
    assert rec["generator"]==hash_file(BASE/"p16_pools.py")
    with np.load(archive,allow_pickle=False) as z:
        ix = [z["labels"].tolist().index(k) for k in NAMES]
        y, selected, v = z["actual"], z["chosen"][ix].astype(int), z["values"][ix]
        fields = z["fields"].tolist()
    with np.load(data,allow_pickle=False) as z:
        assert z["names"].tolist()==NAMES and z["modes"].tolist()==list(CONDITIONS)
        p = z["choices"].astype(int)
    assert p.shape==(20,8*n,len(CONDITIONS)) and p.min()>=0 and p.max()<49
    assert y.shape==(n*8,49) and np.isfinite(y).all()
    for i,k in enumerate((1,2,4,7)):
        assert np.isin(p[:,:,i],pool(k)).all()
    for i,key in enumerate(NAMES):
        differences = (p[i,:,3]!=selected[i]).sum()
        assert rec["mismatches"][key] == [0,0.,int(differences)]
        if i>=2:
            assert differences==0
    recalc = OUT/f"p16_native_{panel}.npz"
    info = json.loads(recalc.with_suffix(".json").read_text())
    assert info["digest"]==hash_file(recalc) and info["generator"]==hash_file(BASE/"p16_native.py")
    assert info["source"]==hash_file(archive) and info["pools"]==hash_file(data)
    assert info["panel"]==panel and info["parents"]==n and not info["hardware"]
    old_pick = p[:,:,3].copy()
    gaps = np.zeros_like(selected, dtype=float)
    with np.load(recalc, allow_pickle=False) as f:
        p[:2] = f["choices"]
        gaps[:2] = f["gap"]
    assert np.isfinite(gaps).all() and gaps.min() >= 0
    np.testing.assert_array_equal(p[:,:,3],selected)
    for i,k in enumerate((1,2,4,7)):
        assert np.isin(p[:,:,i],pool(k)).all()
    assert p.max()<49 and p.min()>=0
    return y,selected,p,v,fields,old_pick,gaps


def score(panel):
    n = PANELS[panel][1]
    y,selected,p,v,fields,old_pick,gaps = source(panel)
    r = np.arange(len(y))
    opt = y.min(1)
    truth = y[r,selected]
    reg = truth-opt
    floor = y.reshape(-1,7,7).min(2)[r,selected//7]
    first,rest = floor-opt, truth-floor
    assert first.min()>=0 and rest.min()>=0
    np.testing.assert_allclose(first+rest,reg,atol=1e-10)
    np.testing.assert_allclose(reg.reshape(20,n,8).mean(-1),v[:,:,fields.index("regret")],rtol=0,atol=1e-8)
    prices = y[r[:,None],p]
    # Pool gains use a single rebuilt table, including its tie order at size 49.
    current = prices[:,:,3]
    dx = prices[:,:,4:] - current[:,:,None]
    methods = average(np.stack([reg,first,rest,prices[:,:,0]-current,*[a for a in dx.transpose(2,0,1)]],axis=-1))
    labels = ["regret","first","rest","gain7to49",*CONDITIONS[4:]]
    assert methods.shape==(len(MODELS),len(y),len(labels))
    groups, pairs, pools, changes, runs = [],[],[],[],[]
    for j,name in enumerate(NAMES):
        runs.append(dict(panel=panel,name=name,parents=n,regret=reg[j].mean(),first=first[j].mean(),
                         rest=rest[j].mean(),mismatches=int((old_pick[j]!=selected[j]).sum()),
                         max_cost_gap=abs(y[r,old_pick[j]]-truth[j]).max(),
                         native_price_gap=gaps[j].max(),final_mismatch=int((p[j,:,3]!=selected[j]).sum())))
    for task,ix in sets(n):
        parents = ix.reshape(-1,8)[:,0]//8
        for j,(name,ids) in enumerate(GROUPS.items()):
            m = methods[j,ix]
            row = dict(panel=panel,task=task,name=name,parents=len(parents),seeds=len(ids),
                       **dict(zip(labels,m.mean(0))))
            row["worst1"] = np.sort(m[:,0])[-math.ceil(len(ix)/100):].mean()
            for k in ("position","effect","energy","spread","all_miss","agree_miss"):
                row[k] = v[ids][:,parents,fields.index(k)].mean()
            groups.append(row)
            for a,k in enumerate((1,2,4,7)):
                low = y[ix][:,pool(k)].min(1)
                chosen = prices[ids][:,ix,a].mean(0)
                pools.append(dict(panel=panel,task=task,name=name,plans=7*k,parents=len(parents),
                        oracle=low.mean(),selected=chosen.mean(),in_pool=(chosen-low).mean(),
                        global_regret=(chosen-opt[ix]).mean(),oracle_room=(low-opt[ix]).mean(),
                        delta_to49=(chosen-current[ids][:,ix].mean(0)).mean()))
        for i,row in paired(methods[:,ix],task,panel,list(comparisons())):
            pairs.append(dict(metric=labels[i],**row))
        # Absolute paired change from each model's own re-evaluated full plan.
        vals = methods[:,ix,3:].transpose(1,0,2).reshape(len(parents),8,len(MODELS),-1).mean(1)
        lo,hi = intervals(vals)
        for j,name in enumerate(MODELS):
            for k,metric in enumerate(labels[3:]):
                changes.append(dict(panel=panel,task=task,name=name,metric=metric,parents=len(parents),
                    mean=vals[:,j,k].mean(),low95=lo[j,k],high95=hi[j,k]))
    return dict(static=groups,static_pairs=pairs,pools=pools,interactions=changes,static_runs=runs)


def drive():
    rows = []
    archive = OUT/"p15_clock_stats.npz"
    info = json.loads(archive.with_name("p15_clock_receipt.json").read_text())
    assert info["stats"]==hash_file(archive)
    readers = ["bank","raw"]+[f"{s}_{k}_5101" for s in SIZES for k in ("fork","plain","gru")]
    names = ["gn4"]+[k+"_"+a for k in readers for a in ("all","accept")]
    for panel in ("new","load"):
        with np.load(archive, allow_pickle=False) as f:
            y = f[panel+"_actual"]
            p = f[panel+"_pick"].T.astype(int)
        assert y.shape==(1024,49) and p.shape==(17,1024)
        r = np.arange(len(y))
        value = y[r,p]
        minimum = y.reshape(-1,7,7).min(2)[r,p//7]
        parts = np.stack((value-y.min(1), minimum-y.min(1),value-minimum),-1)
        for task,ix in sets(128):
            by_parent = parts[:,ix].reshape(len(names),-1,8,3).mean(2).transpose(1,0,2)
            diff = by_parent-by_parent[:,:1]
            lo,hi = intervals(diff)
            for i,name in enumerate(names):
                for j,key in enumerate(("regret","first","rest")):
                    rows.append(dict(panel=panel,task=task,parents=len(by_parent),model=name,metric=key,
                               mean=by_parent[:,i,j].mean(),delta=diff[:,i,j].mean(),
                               low95=lo[i,j],high95=hi[i,j]))
    return rows


def tests():
    u,v = np.ogrid[:7,:7]
    pred = (u+2*v).reshape(1,-1).astype(float)
    np.testing.assert_array_equal(decompose(pred,pred),0)
    # True interaction reduces matrix MSE but worsens the selected action.
    actual = pred + 10
    actual[0,1] = 9
    guess = 2*actual
    m,a,b,_ = components(guess)
    hybrid = (m+a+b+components(actual)[-1]).reshape(1,-1)
    assert ((hybrid-actual)**2).mean() < ((guess-actual)**2).mean()
    assert guess.argmin()==1 and hybrid.argmin()==0
    assert actual[0,hybrid.argmin()] > actual[0,guess.argmin()]
    for a,b in zip((1,2,4),(2,4,7)):
        assert set(pool(a)) < set(pool(b))
    print("PASS synthetic zero interaction, rank counterexample and nested pools")


def main(write):
    tests()
    tables = {}
    for panel in PANELS:
        for key,rows in score(panel).items():
            tables.setdefault(key,[]).extend(rows)
    tables["drive"] = drive()
    for k,v in tables.items():
        table(k,v,write)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    main(parser.parse_args().write)
