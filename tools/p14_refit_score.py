"""Recalculate label discrepancy and whole-policy changes from released arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_score import read,LIST
from p14_tables import OUT,table,intervals,hash_file

PATH=OUT/"p14_refit_targets.npz"


def extract():
    from p14_intervene import values
    from p14_data import read as dataset
    d=dataset("train")
    q=values("train")
    np.savez_compressed(PATH,q=q,follow=d["follow"],gn=d["action"],rms=d["rms"])


def score(write):
    cfg=json.loads((OUT/"p14_refit_receipt.json").read_text())
    prior=json.loads((OUT/"p14_labels_receipt.json").read_text())
    issued=json.loads((OUT/"p14_exact_receipt.json").read_text())["config"]["ideal"]["networks"]
    assert len(cfg["models"])==len(cfg["export"])==18 and cfg["live_steps"]==384
    for row in cfg["export"]:
        key=row["kind"]+"_"+str(row["seed"])
        new=cfg["models"][key]
        old=prior["models"][key]
        c=new["config"]
        for k in ("batch","steps","seed","kind","tie","batch_sha"):
            assert c[k]==old["config"][k]
        assert c["signature"]==cfg["sha"] and new["exit"]==0 and row["parameters"]==old["parameters"]
        assert row["weights"]==new["sha"]["weights.bin"]
        if c["seed"]==5101 and c["kind"] in issued:
            assert issued[c["kind"]]==row["weights"]
        assert row["error"]<1.e-4 and row["n"]==1024
    with np.load(PATH,allow_pickle=False) as f:
        q,p,a,y=[f[k] for k in ("q","follow","gn","rms")]
    assert q.shape==p.shape==(4096,12,7) and cfg["targets"]==q.size
    for x in (q,p):
        np.testing.assert_allclose(np.take_along_axis(x,a[...,None],-1)[...,0],
                                   np.broadcast_to(y[:,None],a.shape),atol=1.e-8,rtol=0)
    assert abs(abs(p-q).mean()-cfg["proxy_mae"])<1.e-8
    assert abs(abs(p-q).max()-cfg["proxy_worst"])<1.e-8
    assert (q.argmin(2)!=p.argmin(2)).sum()==cfg["proxy_disagree"]
    labels=[]
    for t in range(-1,12):
        sl=slice(None) if t<0 else slice(t,t+1)
        est=p[:,sl]
        target=q[:,sl]
        d=abs(est-target)
        pick=est.argmin(-1)
        regret=np.take_along_axis(target,pick[...,None],axis=2)[...,0]-target.min(-1)
        labels.append(dict(tick=t,events=len(pick.ravel()),changes=int((pick!=target.argmin(-1)).sum()),
               over1=int((regret>1).sum()),mae=d.mean(),max=d.max(),regret=regret.mean(),
               worst=regret.max(),over_1e_8=int((regret>1.e-8).sum())))
    rows=[]
    left,_=read("approx","ideal")
    right,_=read("exact","ideal")
    np.testing.assert_array_equal(left[:,:2],right[:,:2])
    for task in range(5):
        early=left.reshape(128,8,-1).mean(1)
        late=right.reshape(128,8,-1).mean(1)
        if task:
            early,late=early[task-1::4],late[task-1::4]
        delta=late-early
        ci=intervals(delta)
        for j,k in enumerate(LIST):
            x=delta[:,j]
            rows.append(dict(task=task,method=k,parents=len(x),mean=x.mean(),low=ci[0,j],high=ci[1,j],
                 better=int((x< -1.e-8).sum()),worse=int((x>1.e-8).sum())))
    table("refit_labels",labels,write)
    table("refit_ideal",rows,write)
    print("PASS repeated GN4 and finite horizon baselines, 18 native exports, data",hash_file(PATH))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    args=cli.parse_args()
    if args.extract:
        extract()
    score(args.extract)
