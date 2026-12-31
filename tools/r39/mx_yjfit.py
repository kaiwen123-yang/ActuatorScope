"""Independent cuts in the unaltered prefix. No hidden measurements enter the forecaster."""
from yj_model import *
def prefix(k):return sources(k)+tuple(DIR/"yjdata"/key(t,j)/"done.json"for t,j in chunks()if t==k)
def plan():
    f=START+("mx_yjfit.py",)+prefix("fit")+tuple(DIR/"yaports"/key("fit",j)/"done.json"for j in range(0,432,4))
    f+=tuple(DIR/"wameasure"/token("fit",j,0)/"done.json"for j in range(432))
    q={name(k,j):Task("mx_yjfit.py",(k,j),files=f,gpu=14500)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_yjfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(name(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"fit.csv",x)
        result(dict(n=len(x),steps=sum(v["steps"]for v in x),peak=max(v["memory_mb"]for v in x),drop=max(v["drop"]for v in x)))
    else:learn(sys.argv[1],int(sys.argv[2]),out)
