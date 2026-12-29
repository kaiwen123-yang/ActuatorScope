"""Fit low-capacity baselines on the same parents and seal all forecasts before intervention scores."""
from dx_duoscore import *

def plan():
    verify_graph("dxduet",True);verify_graph("dxduofit",True)
    jobs={"fit_"+k:Task("mx_dxduoscore.py",("fit",k),files=D_FILES)for k in LINEAR}
    for k in D_REF:
        jobs[k]=Task("mx_dxduoscore.py",("predict",k),("fit_"+k,)if k in LINEAR else (),files=D_FILES)
    for seed in PSEED:
        for k in DUO_NETS:
            name=f"{k}_{seed}"
            jobs[name]=Task("mx_dxduoscore.py",("predict",name),files=D_FILES)
    jobs["summary"]=Task("mx_dxduoscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":fit_linear(sys.argv[2],out)
    elif op=="predict":predict_key(sys.argv[2],out)
    elif op=="summary":summarize_d(out)
    else:raise ValueError("operation")
