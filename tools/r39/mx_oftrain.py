"""Fit identical data and update schedules for the second B experiment."""
from of_drive import *
def plan():
    verify_graph("ofbranch",True)
    jobs={task(k,s):Task("mx_oftrain.py",(k,s),files=WFILES,gpu=4200)for s in WSEED for k in WNET}
    jobs["summary"]=Task("mx_oftrain.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(task(k,s))/"result.json").read_text())for k in WNET for s in WSEED]
        assert len(rows)==15 and all(r["n"]==288 and r["steps"]==1480 for r in rows)
        result(dict(rows=rows,seeds=WSEED))
    else:fit_w(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
