"""Five ablations on common physical-parent batches. Every model has the same final step."""
from dx_dynlearn import *
def plan():
    verify_graph("dxdynamics",True)
    jobs={f"{k}_{s}":Task("mx_dxdynlearn.py",(k,s),files=DFILES,gpu=3700)for s in SEED_D for k in TYPES}
    jobs["summary"]=Task("mx_dxdynlearn.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    tag=sys.argv[1]
    if tag=="summary":
        runs=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        assert len(runs)==15 and all(r["steps"]==STEPS_D for r in runs)
        result(dict(chronology=SLOTS,kinds=TYPES,seeds=SEED_D,experiments=runs))
    else:train_d(tag,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
