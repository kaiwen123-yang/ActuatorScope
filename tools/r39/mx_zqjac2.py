"""Fresh derivative check. Serialize the NumPy count as a Python integer."""
from mx_flow import result,Task
import mx_zqjac as test
from pathlib import Path
import os
def plan():return {"compare":Task("mx_zqjac2.py",files=test.L_FILES+("qx_stats.py","mx_zqjac.py"))}
if __name__=="__main__":
    test.result=lambda d:result(dict(d,failures=int(d["failures"])))
    test.run(Path(os.environ["MX_OUT"]))
