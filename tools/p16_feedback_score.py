"""B1 read-only score: pair frozen opening decisions with their own GN4 continuation."""
import argparse
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT, hash_file, intervals
from p16_static import GROUPS, MODELS, NAMES, PANELS, comparisons, sets, average, paired
from p16_tables import table


def inputs(panel):
    roll = OUT/"p15_final_roll.npz"
    roll_info = json.loads(roll.with_suffix(".json").read_text())
    assert hash_file(roll)==roll_info["sha"]
    cfg = roll_info["configs"][panel]
    assert cfg["parents"]==32 and cfg["root"]==PANELS[panel][0]
    ids = [cfg["names"].index(k) for k in NAMES]
    with np.load(roll,allow_pickle=False) as z:
        actions = z[panel+"_actions"][:,ids].astype(int)
        pair = z[panel+"_pairs"][:,ids].astype(int)
        rms = z[panel+"_rms"][:,ids]
    np.testing.assert_array_equal(actions,pair//7)
    assert pair.shape==(256,20,12)
    qpath = OUT/f"p16_q_{panel}.npz"
    info = json.loads(qpath.with_suffix(".json").read_text())
    assert info["digest"]==hash_file(qpath) and info["source"]==hash_file(roll)
    assert info["generator"]==hash_file(Path(__file__).with_name("p16_intervene.py"))
    assert info["parents"]==32 and info["replay"] and not info["hardware"]
    assert info["root"]==cfg["root"]
    with np.load(qpath,allow_pickle=False) as z:
        q,follow = z["q"],z["follow"]
    for v in (q,follow):
        assert v.shape==(256,12,7) and np.isfinite(v).all()
        old = np.take_along_axis(v,actions[:,0,:,None],axis=2).squeeze(2)
        np.testing.assert_allclose(old,np.broadcast_to(rms[:,:1],old.shape),atol=1e-9,rtol=0)
    np.testing.assert_array_equal(q[:,-1],follow[:,-1])
    depth = OUT/f"p15_depth_{panel}.npz"
    assert hash_file(depth)==json.loads(depth.with_suffix(".json").read_text())["sha"]
    with np.load(depth,allow_pickle=False) as z:
        y = z["actual"][:256]
        once = z["chosen"][[z["labels"].tolist().index(k) for k in NAMES],:256].T
    return y, once, actions, pair, rms, q,follow


def score(panel):
    y,once,actions,pair,rms,q,follow = inputs(panel)
    r = np.arange(256)[:,None]
    k = pair[:,:,0]
    fixed = y[r,k]
    first = q[r,0,k//7]
    approx = follow[r,0,k//7]
    np.testing.assert_allclose(first[:,0],rms[:,0],rtol=0,atol=1e-9)
    regret = first-q[:,0].min(1,keepdims=True)
    margin = rms[:,0,None]-q.min(2)
    missed = np.take_along_axis(q,follow.argmin(2)[:,:,None],axis=2).squeeze(2)-q.min(2)
    assert missed.min()>=0 and margin.min()>=-1e-9
    metrics = ("fixed","follow","one_then_gn","first_regret","rolling","after_first")
    mat = np.stack((fixed,approx,first,regret,rms,rms-first),axis=-1)
    values = average(mat.transpose(1,0,2))
    base = mat[:,0]
    detail, rows, pairs, windows = [],[],[],[]
    for i,key in enumerate(NAMES):
        detail.append(dict(panel=panel,method=key,n=256,changed=int((k[:,i]!=once[:,i]).sum()),
                           max_gap=abs(y[r[:,0],once[:,i]]-fixed[:,i]).max(),
                           first_net=(first[:,i]-first[:,0]).mean(),roll_net=(rms[:,i]-rms[:,0]).mean()))
    for task,ix in sets(32):
        for j,(name,ids) in enumerate(GROUPS.items()):
            effect = mat[ix][:,ids]-base[ix,None]
            a,b,c = (effect[:,:,x] for x in (0,2,4))
            changed = (actions[ix][:,ids,0]!=actions[ix,0,0,None])
            opposed = (np.sign(a)!=np.sign(b)) & (abs(a)>1e-8) & (abs(b)>1e-8)
            rows.append(dict(panel=panel,task=task,name=name,parents=len(ix)//8,seeds=len(ids),
                        cases=a.size,**dict(zip(metrics,values[j,ix].mean(0))),
                        first_changed=int(changed.sum()),opposite=int(opposed.sum()),
                        first_over1=int((b>1).sum()),roll_over1=int((c>1).sum()),
                        first_best=b.min(),first_worst=b.max(),roll_best=c.min(),roll_worst=c.max()))
        for i,row in paired(values[:,ix],task,panel,list(comparisons())):
            pairs.append(dict(metric=metrics[i],**row))
        for label,sl in (("all",slice(12)),("opening",slice(3)),("late",slice(3,12)),
                         *((str(t),slice(t,t+1)) for t in range(12))):
            a,b = margin[ix,sl],missed[ix,sl]
            x = np.stack([a,b],axis=-1).reshape(len(ix)//8,-1,2).mean(1)
            low,high = intervals(x)
            windows.append(dict(panel=panel,task=task,window=label,parents=len(x),positions=a.size,
                    room=a.mean(),low=low[0],high=high[0],nonzero=int((a>1e-8).sum()),
                    missed=b.mean(),miss_low=low[1],miss_high=high[1],miss_over1=int((b>1).sum()),
                    peak=b.max(),affected=int((b>1).reshape(len(x),-1).any(1).sum())))
    return {"handoff":rows,"handoff_pairs":pairs,"handoff_runs":detail,"windows":windows}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    opt=cli.parse_args()
    tables={}
    for panel in PANELS:
        for name,rows in score(panel).items():
            tables.setdefault(name,[]).extend(rows)
    for key,rows in tables.items():
        table(key,rows,opt.write)
