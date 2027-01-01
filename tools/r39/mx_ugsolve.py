"""Extra convergence checks; old results are immutable. Rebuild only histories containing unfinished directions."""
import mx_ueplan as planner
import ue_budget as control
from mx_ueexec import *
from mx_yadirect import bound
from scipy.optimize import minimize
def optimize(*a,**kw):
    old=minimize(*a,**kw)
    if old.success:return old
    opt=kw.pop("options")
    new=minimize(*a,**kw,options=dict(opt,maxiter=1200,maxls=80,ftol=1.e-12,gtol=1.e-8))
    if not new.success:new.x[:]=0.
    return new
shift=bound(control.direction,minimize=optimize)
moves=bound(control.candidates2,direction=shift)
context=bound(planner.plan_context,candidates2=moves)
choose=bound(planner.assemble,plan_context=context)
def run(r,i):
    with np.load(verify(DIR/"ueplan"/tag(r,i))/"plan.npz")as f:p=dict(f)
    b=planner.setup_models();s=sw_sample(r,i);j=NAMES.index("dual")
    q=p["moves"][:,j].copy();stats=p["stats"].copy()
    role=p["role"][:,j].copy()
    for k in range(12):
        if stats[k].all():continue
        d,_=choose(s,r,i,b,k//4,k%4//2,(2,4)[k%2])
        np.testing.assert_array_equal(p["wire"][k],d["wire"])
        np.testing.assert_array_equal(p["prefix"][k],d["prefix"])
        np.testing.assert_array_equal(p["moves"][k,:2],d["moves"][:2])
        q[k]=d["moves"][j];stats[k]=d["stats"];role[k]=d["role"][j]
    plant.robot.cache_clear()
    return dict(new=q,stats=stats,role=role)
F=EF+("mx_ugsolve.py","mx_yadirect.py",TOP/"experiments/r39/ug_solver.md",DIR/"uegrade/summary/done.json")
def plan():
    q={tag(r,i):Task("mx_ugsolve.py",(r,i),files=F+(asset("ueplan",r,i),))for r,i in POP}
    q["summary"]=Task("mx_ugsolve.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(v),done=sum(z["done"]for z in v),solves=24*len(v)))
    else:
        r,i=map(int,sys.argv[1:]);x=run(r,i);np.savez(out/"repair.npz",**x)
        result(dict(r=r,i=i,done=int(x["stats"].sum())))
