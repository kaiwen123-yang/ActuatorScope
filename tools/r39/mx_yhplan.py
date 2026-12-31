"""Construct single-history actions before dispatch, including equal-budget pairs."""
from mx_yhseries import (history,predictions,FH,POP,ROOTS,tag,DIR,verify,dep,Task,Path,result,export,os,np,json,
    sys,packseq,initialize,sw_sample,collect,record,plant,setup,key,BATCH)
from yh_policy import MODES,T,solve
from mx_flow import TOP
H=FH+("mx_yhseries.py","mx_yhplan.py","yh_policy.py","yc_solve.py","wa_solver.py","zu_core.py",
      "zx_joint.py","dx_activeqp.cpp","zk_solve.py",DIR/"yhseries/summary/done.json",TOP/"experiments/r39/yh_risk.md")
def plans(r,i):
    z=history(r,i);z.update(predictions(r,i))
    return z
def loadcase(r,i):
    setup(66400)
    m,weights,n=initialize()
    s=sw_sample(r,i);d=plans(r,i)
    for h,w in enumerate(weights):
        a,t=collect(s,m,w[0],r,i,0);v,c,p,geo,*_=record(a,t,n)
        np.testing.assert_array_equal(t["cmd"],d["cmd"][h])
        x={k:y[h]for k,y in d.items()};np.testing.assert_array_equal(x["past"],p)
        yield v,x,geo
    plant.robot.cache_clear()
def run(r,i,out):
    d=packseq([solve(*p)for p in loadcase(r,i)])
    np.savez(out/"plan.npz",**d)
    result(dict(r=r,i=i,gap=float(d["proof"][:,:,4].max()),amount=float(abs(d["alpha"]@T.T).max())))
def report(out):
    q=packseq([dict(np.load(dep(tag(r,i))/"plan.npz"))for r,i in POP])
    z=abs(q["alpha"]@T.T).max(-1)*1000.;p=q["proof"]
    assert abs(z[:,:,-5]-z[:,:,-4]).max()<1.e-8 and abs(z[:,:,-3]-z[:,:,-2]).max()<1.e-8
    rows=[]
    for j,k in enumerate(MODES):
        active=z[:,:,j]>1.e-9
        row=dict(method=k,histories=active.size,active=int(active.sum()),parents=int(active.all(1).sum()),
            mean_mrad=z[:,:,j].mean(),max_mrad=z[:,:,j].max(),valid="",max_condition="",primal="",slack="")
        if j<p.shape[2]:row.update(valid=int(p[:,:,j,1].sum()),max_condition=p[:,:,j,5].max(),
               primal=p[:,:,j,6].max(),slack=p[:,:,j,7].max())
        rows.append(row)
    export(out/"actions.csv",rows)
    result(dict(n=len(POP),methods=len(MODES),total=int(z.size),peak_mrad=float(z.max()),gap=float(p[:,:,:,4].max()),
             valid=int(p[:,:,:,1].sum()),qp=int(p[:,:,:,1].size)))
def asset(r,i):return (DIR/"yhscene"/tag(r,i)/"done.json",DIR/"yhseries"/key(POP.index((r,i))//BATCH*BATCH)/"done.json")
def plan():
    q={tag(r,i):Task("mx_yhplan.py",(r,i),files=H+asset(r,i))for r,i in POP}
    q["summary"]=Task("mx_yhplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
