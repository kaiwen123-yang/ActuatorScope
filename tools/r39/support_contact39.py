"""Re-score existing frozen OMX predictions in the designated task axis.

The distance between estimated and observed signed force is the length of the
interval of setpoints for which their proportional feedback signs disagree.
No action or threshold selection performed here.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
import metric_score39 as old


def compute():
    lock=old.read(old.LOCK)
    data=old.old.data.get()
    source=Path(__file__).resolve().parents[2]/"experiments/r39/metric_force_records.csv"
    with source.open() as f:
        prev={(r["panel"],r["axis"],r["method"],int(r["record"])):r for r in csv.DictReader(f)}
    for axis in old.AXES:
        n="xyz".index(axis)
        lateral=[j for j in range(3) if j!=n]
        for i,panel in enumerate(old.TRIALS):
            g,mask=old.arrays(data,axis,i)
            obs=g["F"]
            for kind in ("plain","both","noquiet"):
                out=old.defaultdict(list)
                for seed in old.SEEDS:
                    f,_,_,r=old.train.files(axis,kind,seed)
                    assert lock["items"][f.stem]==old.sha(r) and old.sha(f)==old.read(r)["output"]
                    archive=old.load(f)
                    y=archive[panel+"_contact"][mask].astype(float)
                    zero=archive[panel+"_reference"][mask].astype(float)
                    assert y.shape==zero.shape==obs.shape
                    for rec in np.unique(g["group"]):
                        z=g["group"]==rec
                        actual=obs[z]
                        residual=y[z]-actual
                        normal=abs(residual[:,n])
                        size=np.linalg.norm(actual,axis=1)
                        known=abs(actual[:,n])>1.
                        opposite=known & (actual[:,n]*y[z,n]<0)
                        missed=(np.linalg.norm(y[z],axis=1)<=1.) & (size>1.)
                        refnorm=np.linalg.norm(zero[z],axis=1)
                        out[int(rec)].append([len(actual),
                                np.sqrt(np.mean(np.sum(residual**2,1))),
                                normal.mean(),np.percentile(normal,95),
                                np.sqrt(np.mean(np.sum(residual[:,lateral]**2,1))),
                                np.mean(refnorm>1),known.sum(),opposite.sum(),
                                (size>1.).sum(),missed.sum()])
                for rec,sets in out.items():
                    assert len(sets)==3
                    v=np.mean(sets,axis=0)
                    assert abs(float(prev[panel,axis,kind,rec]["contact_N"])-v[1])<1e-5
                    yield dict(panel=panel,axis=axis,method=kind,record=rec,
                               rows=int(v[0]),vector_rms=v[1],normal_mae=v[2],
                               normal_p95=v[3],lateral_rms=v[4],ref_over_one=v[5],
                               axial_count=int(v[6]),opposite_count_seed_mean=v[7],
                               event_count=int(v[8]),miss_count_seed_mean=v[9])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    assert __debug__
    rows=list(compute())
    assert len(rows)==162
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"support_contact.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for tag in old.TRIALS:
        for method in ("plain","both","noquiet"):
            arr=[r for r in rows if r["panel"]==tag and r["method"]==method]
            print(tag,method,len(arr),np.mean([[r[k]for k in ("vector_rms","normal_mae",
                     "normal_p95","lateral_rms","ref_over_one")]for r in arr],0),
                  np.sum([[r[k]for k in ("axial_count","opposite_count_seed_mean",
                          "event_count","miss_count_seed_mean")]for r in arr],0))
