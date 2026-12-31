"""Only input statistics and frozen conditional risk weights. No actual closed-loop records."""
from mx_yobank import *
from yo_policy import nets,matrices,moves,policy,RUN,POL,T
from mx_yhseries import initialize
from mx_ynpredict import assets,F0
F=tuple(dict.fromkeys(S+F0+("mx_yoplan.py","yo_policy.py","mx_yobank.py","yh_policy.py","yc_solve.py","wa_solver.py","zu_core.py",
    "dx_activeqp.cpp","mx_ynpredict.py","mx_yhseries.py",DIR/"yobank/summary/done.json",DIR/"yngrade/summary/done.json",
    TOP/"experiments/r39/yo_guard.md",*(h for k in ("joint","atoms","diagonal")for h in assets(k)))))
def single(r,i,model,library):
    d=read(r,i)
    q=matrices(d,library)
    s=sw_sample(r,i);m,weights,n=model;rows=[]
    for j,w in enumerate(weights):
        a,h=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(h["cmd"],d["cmd"][j])
        v,c,p,geo,*_=record(a,h,n)
        rows.append(moves({k:x[j]for k,x in d.items()},geo,v,{k:x[j]for k,x in q.items()}))
    plant.robot.cache_clear()
    return packseq(rows)
BATCH=3
def groups():return range(0,len(POP),BATCH)
def key0(j):return "p"+str(j)
def entry(r,i):return DIR/"yoplan"/key0(POP.index((r,i))//BATCH*BATCH)
def plan():
    q={key0(j):Task("mx_yoplan.py",(j,),files=F+tuple(asset(r,i)for r,i in POP[j:j+BATCH]))for j in groups()}
    q["summary"]=Task("mx_yoplan.py",("summary",),tuple(q));return q
def report(out):
    a=packseq([dict(np.load(dep(key0(j//BATCH*BATCH))/(tag(r,i)+".npz")))for j,(r,i)in enumerate(POP)])
    z=abs(a["alpha"]@T.T).max(-1)*1000.
    assert abs(z[:,:,POL.index("match_blend")]-z[:,:,POL.index("match_coarse")]).max()<1.e-9
    export(out/"doses.csv",[dict(method=k,n=z[:,:,j].size,mean_mrad=z[:,:,j].mean(),
         maximum=z[:,:,j].max(),active=int((z[:,:,j]>1.e-8).sum()))for j,k in enumerate(POL)])
    proof=a["proof"];g=a["guards"]
    result(dict(n=len(POP),methods=len(POL),gap=float(a["check"].max()),solved=int(proof[...,0].sum()),
        qp=int(proof[...,0].size),metric=float(proof[...,1].max()),
        guarded=(g[...,0]<1.).sum((0,1)).tolist(),stopped=(g[...,0]==0.).sum((0,1)).tolist()))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        setup(67440);m=initialize();n=nets()
        j=int(sys.argv[1])
        for r,i in POP[j:j+BATCH]:np.savez(out/(tag(r,i)+".npz"),**single(r,i,m,n))
        result(dict(j=j,n=BATCH))
