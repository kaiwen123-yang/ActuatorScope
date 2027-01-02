"""Match mechanism sets at both decision cuts. One prefix per executed first policy."""
from mx_tnplan import (F0,SPEC,tag,DIR,TOP,Task,verify,dep,export,result,Path,np,json,os,sys)
from tq_control import (ALL,RULES,pack,init,condition,plant,START,RADIUS)
ROOTS=(4900031,4900032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
F=F0+("mx_tnplan.py","mx_tqplan.py","tq_control.py","mx_tnexec.py",TOP/"experiments/r39/tq_design.md",
      DIR/"tnexec/summary/done.json")
def run(r,i,nets):
    rows=[]
    for h,rep,den in SPEC:
        v=condition(r,i,h,den,rep,nets)
        assert np.max(abs(v["delta"]))<RADIUS+1.e-9
        rows.append(v)
    p=pack(rows);plant.robot.cache_clear()
    assert np.isfinite(p["proof"]).all()
    for k in range(1,len(ALL),3):
        np.testing.assert_array_equal(p["delta"][:,k,:START],p["delta"][:,k+1,:START])
    return p
def plan():
    q={tag(r,i):Task("mx_tqplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_tqplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        times=[];s=[]
        for r,i in POP:
            p=dep(tag(r,i))
            with np.load(p/"choice.npz")as v:
                times.append(v["time"]);s.append(v["proof"])
        x=np.concatenate(times)*1000.;v=np.concatenate(s)
        rows=[]
        for j,k in enumerate(RULES):
            for slot,label in enumerate(("first","update","late")):
                t=x[:,j,slot];p=v[:,j,slot]
                rows.append(dict(model=k,stage=label,n=len(t),nonzero=int((p[:,2]>0.).sum()),
                   ms50=np.median(t),ms95=np.quantile(t,.95),within275=int((t<=275.).sum()),max_urad=1.e6*p[:,6 if not slot else 5].max()))
        export(out/"stages.csv",rows)
        result(dict(n=len(POP),methods=ALL,stages=len(x)))
    else:
        r,i=map(int,sys.argv[1:]);v=run(r,i,init());np.savez(out/"choice.npz",**v)
        result(dict(root=r,i=i,peak=float(abs(v["delta"]).max())))
