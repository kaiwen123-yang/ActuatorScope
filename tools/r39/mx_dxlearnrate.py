"""Fixed end-step and three initializations for the drive response and mechanism updates."""
from dx_learnrate import *
import json

def plan():
    verify_graph("dxmixture",True);verify_graph("dxshape",True)
    jobs={f"{k}_{s}":Task("mx_dxlearnrate.py",(k,s),files=LEARN_FILES,gpu=10300)for s in RSEEDS for k in KIN}
    jobs["summary"]=Task("mx_dxlearnrate.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":
        rows=[json.loads((dep(i)/"result.json").read_text())for i in json.loads(os.environ["MX_DEPS"])]
        assert len(rows)==len(KIN)*len(RSEEDS)
        result(dict(steps=STEPS_R,methods=KIN,jobs=rows))
    else:train(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
