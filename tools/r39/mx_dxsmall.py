"""Limited capacity ablation. Two regularizers with fixed sample size and end step."""
import json
from dx_small import *

def plan():
    verify_graph("dxteach",True);verify_graph("dxevidence",True)
    jobs={f"net_{k}_{s}":Task("mx_dxsmall.py",(k,s),files=LOWFILE,gpu=5300) for s in LOWSEED for k in LOW}
    jobs["summary"]=Task("mx_dxsmall.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        h=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        assert all(v["steps"]==TICKS for v in h)
        result(dict(signed=len(h),fixed_update=TICKS,runs=h))
    else:fit_small(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
