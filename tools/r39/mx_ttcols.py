import os
from tt_columns import DIR,Path,rebuild,check_indices
from mx_flow import Task,result
STAGES=("tn","tq")
def inputs(stage):
    root=DIR/(stage+"exec")
    return (root/"summary"/"done.json",*sorted(root.glob("p*/done.json")))
def plan():
    f=("tt_columns.py","tm_program.py","mx_tnexec.py","qx_stats.py",*(p for s in STAGES for p in inputs(s)))
    return {"summary":Task("mx_ttcols.py",files=f)}
def recalc(stages):
    out=Path(os.environ["MX_OUT"])
    result(dict(test=check_indices(),recalculated=[rebuild(k,out)for k in stages]))
if __name__=="__main__":recalc(STAGES)
