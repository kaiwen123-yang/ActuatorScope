"""Paired ideal relaxations in a local finite-response program. Requires only public tables."""
import csv,statistics
from pathlib import Path
def compute():
    p=Path(__file__).resolve().parents[2]/"experiments"/"r39"/"zb_slide_individual.csv"
    values={}
    with p.open(encoding="utf8",newline="")as f:
        for row in csv.DictReader(f):
            key=(int(row["parent"]),row["arm"])
            assert key not in values
            values[key]=1000.*float(row["slide_N"])
    assert len(values)==96*5
    diff=lambda a,b:[values[j,a]-values[j,b]for j in range(96)]
    cue=diff("after5","shared")
    timing=diff("early","after5")
    pose=diff("after5","no_pose")
    assert min(cue+timing+pose)>=-1.e-5
    return {"per_mechanism_mN":statistics.median(cue),"early_mN":statistics.median(timing),
           "pose_mN":statistics.median(pose),"earlier_larger":sum(u>v for u,v in zip(timing,cue)),"n":len(cue)}
if __name__=="__main__":print(compute())
