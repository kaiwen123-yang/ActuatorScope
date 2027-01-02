from mx_tcexec import (EFILES,DEV,DIR,tag,verify,dep,Task,result,old,plans,KIND,T,METHODS,np,Path,os)
from tc_score import save,evaluate
from zp_move import feasible
NAMES=(*METHODS, *KIND[1:])
TESTS=(("scale15","coarse"),("scale15","tiny"),("scale0","coarse"),("cut","coarse"),("partial","coarse"),
       ("scale16","coarse"),("smooth","coarse"),("same15","coarse"),("same0","coarse"),("scale15","partial"))
def get(r,i):
    p=plans(r,i)
    with np.load(verify(DIR/"tcexec"/tag(r,i))/"path.npz")as f:
        x=old(r,i);y=np.concatenate((x["y"],f["y"][:,:,1:]),2)
        command=f["changed"].astype(float);gap=abs(f["y"][:,:,0]-x["y"][:,:,METHODS.index("coarse")]).max()
        delta=(p["alpha"]@T.T).reshape(3,len(KIND),39,6)
        q=abs(delta).max((2,3));applied=abs(command).max((3,4))
        return dict(y=y.reshape(12,len(NAMES),40),gap=gap,passed=feasible(p["pred"].max(2)),alpha=q,
            actual=applied,j1=np.abs(command[...,0]).max(-1),drift=np.sqrt(((command-delta[:,None])**2).mean((3,4))))
def plan():
    f=EFILES+("mx_tcexec.py","tc_score.py","mx_tcgrade.py","zp_move.py",DIR/"tcexec/summary/done.json",
       *(DIR/k/tag(r,i)/"done.json"for k in ("tcplan","tbref","tcexec")for r,i in DEV))
    return {"summary":Task("mx_tcgrade.py",files=f)}
def run(out):
    a=[get(r,i)for r,i in DEV];s={k:np.stack([v[k]for v in a])for k in a[0]}
    assert s["gap"].max()<1.e-8
    rows=evaluate(s["y"],NAMES,DEV,TESTS)
    t=[]
    for j,k in enumerate(KIND):
        p=s["alpha"][...,j];e=s["actual"][...,j]
        t.append(dict(method=k,n=p.size,nonzero=int((p>1.e-12).sum()),passed=int(s["passed"][...,j].sum()),
            mean_start_urad=1.e6*p.mean(),max_start_urad=1.e6*p.max(),mean_applied_urad=1.e6*e.mean(),
            max_applied_urad=1.e6*e.max(),mean_J1_urad=1.e6*s["j1"][...,j].mean(),drift_urad=1.e6*s["drift"][...,j].mean(),
            same_dose=int((abs(p-s["alpha"][...,0])<1.e-10).sum())))
    rows["permissions"]=t;save(out,rows)
    result(dict(methods=len(NAMES),n=len(DEV),gap=float(s["gap"].max()),logical=int(np.prod(s["y"].shape[:-1]))))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
