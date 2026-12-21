"""New, disjoint P33 validation cohorts following the second registration."""
from pathlib import Path
import argparse
from unittest.mock import patch
import p33_inputs as source

SPEC={"nominal":(33122103,1.),"heavy":(33122103,1.65),"shift":(33122104,1.65)}
PLAN=Path(__file__).parents[1]/"experiments/phase1/p33_repeat_plan.md"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=9)
    a=p.parse_args()
    assert source.digest(PLAN)=="0b099550720a758b9ed0424dd60144cbf59057cea852167535743ca3df7250bc"
    (a.z/"fresh/cache").mkdir(exist_ok=True,parents=True)
    with patch.dict(source.SPEC,SPEC,clear=True):
        source.main(a.x,a.d,a.b,a.c,a.t,a.z/"fresh",a.jobs)
