from yn_learn import *
def plan():
    f=F+("mx_ynfit.py",DIR/"ynbasis/fit/done.json")
    q={name(k,j):Task("mx_ynfit.py",(k,j),files=f,gpu=6400)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_ynfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(name(k,j))/"result.json").read_text())for j in SEEDS for k in KINDS]
        export(out/"training.csv",x);result(dict(n=len(x),steps=sum(v["steps"]for v in x),eig=min(v["eig"]for v in x),
        gap=max(v["gap"]for v in x),sym=max(v["sym"]for v in x),memory=max(v["memory"]for v in x)))
    else:learn(sys.argv[1],int(sys.argv[2]),out)
