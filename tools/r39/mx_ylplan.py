"""Commit all trajectories in the planned 2x2 contrast without any outcome files."""
from mx_ylbank import *
from mx_yhseries import initialize
from yl_policy import direction,policy,fields,POL,T,VARIANTS
F=S+("mx_ylbank.py","mx_ylplan.py","yl_policy.py","yh_policy.py","yc_solve.py","wa_solver.py","zu_core.py","zk_solve.py",
     "dx_activeqp.cpp",DIR/"ylbank/summary/done.json")
def solve(r,i,d=None):
    setup(66812);m,b,n=initialize();s=sw_sample(r,i)
    if d is None:d=read(r,i)
    a=[]
    for j,w in enumerate(b):
        h,t=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(t["cmd"],d["cmd"][j])
        v,c,p,geo,*_=record(h,t,n);x={k:y[j]for k,y in d.items()}
        np.testing.assert_array_equal(p,x["past"])
        a.append(direction(v,x,geo))
    plant.robot.cache_clear()
    return packseq(a)
def plan():
    q={tag(r,i):Task("mx_ylplan.py",(r,i),files=F+(asset(r,i),))for r,i in POP}
    q["summary"]=Task("mx_ylplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        d=packseq([dict(np.load(dep(tag(r,i))/"plans.npz"))for r,i in POP])
        s=abs(d["alpha"]@T.T).max(-1)*1000.;v=d["notes"]
        export(out/"methods.csv",[dict(method=k,n=len(s)*3,nonzero=int((s[:,:,i]>1.e-8).sum()),
            mean_mrad=s[:,:,i].mean(),max_mrad=s[:,:,i].max())for i,k in enumerate(POL)])
        result(dict(n=len(s),solved=int(v[...,1].sum()),qp=int(v[...,1].size),gap=float(v[...,4].max()),methods=len(POL),
              same=float(abs(s[:,:,-6]-s[:,:,-5]).max())))
    else:
        r,i=map(int,sys.argv[1:]);d=solve(r,i)
        np.savez(out/"plans.npz",**d);result(dict(root=r,i=i,n=len(POL),valid=int(d["notes"][...,1].sum())))
