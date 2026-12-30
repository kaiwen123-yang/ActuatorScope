"""Train correction heads on the first 48 parents of the opposite development cohort."""
from of_adapt import *
def plan():
    verify_graph("oftransfer",True)
    jobs={label(r,k,j):Task("mx_ofadapt.py",(r,k,j),files=CROSS_FILES,gpu=3200)for j in INIT for r in CPARENTS for k in ADAPT}
    jobs["summary"]=Task("mx_ofadapt.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        v=[json.loads((dep(label(r,k,j))/"result.json").read_text())for r in CPARENTS for k in ADAPT for j in INIT]
        assert len(v)==18 and all(t["steps"]==640 for t in v)
        result(dict(fits=v,methods=ADAPT,seeds=INIT,train=[0,47],cal=[48,71]))
    else:fit_a(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
