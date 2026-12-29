"""Correction ablation trained via the tangent of the full trajectory. Last iterate locked."""
import json
from dx_refine import *
def key(k,s):
    return f"net_{k}_{s}"

def plan():
    for a in ("dxevidence","dxteach"):verify_graph(a,True)
    jobs={key(k,s):Task("mx_dxneural.py",(k,s),files=RF,gpu=5400)for s in SEEDS2 for k in PROFILES}
    jobs["summary"]=Task("mx_dxneural.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        h=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        assert all(v["steps"]==UPDATES for v in h)
        result(dict(signed=len(h),fixed_update=UPDATES,runs=h))
    else:
        fit_one(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
