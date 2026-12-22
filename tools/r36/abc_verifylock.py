"""Verify immutable trained inputs before evaluating two new development roots."""
from common import *
import abc_plant as p, abc_net as n
import sys
FILE=p.BASE/"locked.json"
def manifest():
    files=sorted(list(TOP.glob("tools/r36/abc_*.py"))+[TOP/"tools/r36/abc_run.sh",TOP/"tools/r36/coupled.py",
           TOP/"experiments/r36/abc_train_plan.md",TOP/"experiments/r36/abc_start.md"])
    return dict(code={f.name:sha(f) for f in files if f.name in (
       'abc_plant.py','abc_net.py','abc_info.py','abc_probe.py','abc_predict.py','abc_evaluate.py','abc_score.py',
       'abc_verifylock.py','abc_run.sh','abc_train_plan.md','abc_start.md','coupled.py')},
       models={n.modelpath(s,m).name:sha(n.modelpath(s,m)) for m in n.MODES for s in SEEDS},
       calibration=sha(p.BASE/"score/temperature.json"),
       folds={k:[sha(f) for f in p.blocks(k)] for k in p.ROOTS})
if __name__=="__main__":
    verify()
    if sys.argv[1:]==["register"]:
        check(not FILE.exists(),"already frozen")
        write(FILE,manifest())
    else:check(json.loads(FILE.read_text())==manifest(),"frozen signatures")
    print("ABC1 signatures",sha(FILE))
