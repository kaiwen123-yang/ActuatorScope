"""A new, untouched panel. Generate only legal packets, priors and original references."""
from mx_ycscene import *
from mx_ycforecast import BMODE
ROOTS=(4430031,4430032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
S=SOURCE+("mx_yhscene.py","mx_ycforecast.py",TOP/"experiments/r39/yh_design.md",
     DIR/"ycscene/summary/done.json")
def plan():
    q={tag(r,i):Task("mx_yhscene.py",(r,i),files=S)for r,i in POP}
    q["summary"]=Task("mx_yhscene.py",("summary",),tuple(q));return q
def history(r,i,fields=None):
    with np.load(verify(DIR/"yhscene"/tag(r,i))/"causal.npz")as b:
        return {k:b[k]for k in (b.files if fields is None else fields)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"checks.csv",q)
        result(dict(roots=ROOTS,n=len(POP),histories=len(POP)*3,gate=sum(d["gate"]for d in q),
                   maxerr=max(d["gap"]for d in q),valid=sum(d["valid"]for d in q)))
    else:
        r,i=map(int,sys.argv[1:]);z=batch(r,i,0,load_all())
        np.savez(out/"causal.npz",**z)
        result(dict(root=r,parent=i,gate=int(z["choice"][:,-1].sum()),gap=float(z["error"].max()),valid=int(z["valid"].sum())))
