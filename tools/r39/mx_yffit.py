"""History observer ablations trained strictly on 432 fitting parents."""
from yf_hidden import *
def plan():
    f=F+sources("fit",True)+("mx_yffit.py",)
    q={name(k,j):Task("mx_yffit.py",(k,j),files=f,gpu=4200)for j in SEEDS for k in MODES}
    q["summary"]=Task("mx_yffit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(name(k,j))/"result.json").read_text())for k in MODES for j in SEEDS]
        export(out/"history.csv",v)
        result(dict(n=len(v),steps=sum(a["steps"]for a in v),gap=max(a["gap"]for a in v),peak=max(a["memory_mb"]for a in v)))
    else:train(sys.argv[1],int(sys.argv[2]),out)
