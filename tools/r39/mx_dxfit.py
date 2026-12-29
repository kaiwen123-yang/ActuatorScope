"""First DX6 comparison. Train on paired histories only. Do not inspect check labels."""
from dx_fit import *

def name(k,s):
    return f"w_{k}_{s}"

def plan():
    verify_graph("dxdata",True)
    jobs={name(k,s):Task("mx_dxfit.py",(k,s),files=NETFILES,gpu=5900)for s in SEEDS for k in KINDS}
    jobs["summary"]=Task("mx_dxfit.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        h=[json.loads((dep(name(k,s))/"result.json").read_text())for s in SEEDS for k in KINDS]
        assert all(x["updates"]==STEPS for x in h)
        result(dict(steps=STEPS,seeds=SEEDS,methods=KINDS,checks=h,selection="final fixed update"))
    else:
        train(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
