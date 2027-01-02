"""Commit the entire mechanism/action forecast before opening simulated future responses."""
from mx_tqplan import F,TOP,DIR,Task,tag,verify,dep,export,result,Path,json,os,sys
from mx_tufit import paths
from ty_forecast import POLICY,MECH,init,context,hypotheses,RULES,MODES,np,predict,plant
import time
ROOTS=(4940031,4940032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
SPEC=tuple((h,den,0)for h in (0,1) for den in (2,4))
FILES=F+("mx_tufit.py","mx_tulabel.py","tu_belief.py","mx_trfit.py","mx_trdata.py","tr_model.py",
     "mx_yadirect.py","tt_repair.py","tc_score.py","ty_belief.py","ty_forecast.py","ty_metrics.py","mx_typlan.py",
     "mx_tygrade.py",TOP/"experiments/r39/ty_design.md",DIR/"tugrade/summary/done.json",DIR/"trfit/normalize/done.json",
     *(p/"done.json"for k in MODES for p in paths(k)))
def run(r,i,nets,group="dev",spec=SPEC):
    data=[];cost=[];cmd=[];hist=[];theta=[];times=[];old=0.
    for h,den,rep in spec:
        d,co=context(r,i,h,den,rep=rep,case=group)
        t=time.monotonic();pred,z=hypotheses(d,co,nets)
        ys=[];cs=[]
        for k in RULES:
            a,b=predict(d,co,pred[k])
            ys.append(a);cs.append(b)
            if i==0 and k=="state1":
                c,e=predict(d,co,pred[k],POLICY[::-1])
                old=max(old,float(abs(a-c[:,::-1]).max()),float(abs(b-e[:,::-1]).max()))
        data.append(ys);cost.append(cs)
        times.append(time.monotonic()-t);cmd.append(d.cmd);hist.append(d.obs);theta.append(z)
    plant.robot.cache_clear()
    a=np.asarray(data);b=np.asarray(cost)
    assert old<1.e-11 and np.isfinite(a).all() and np.isfinite(b).all()
    return dict(traces=a,loads=b,cmd=np.stack(cmd),obs=np.stack(hist),z=np.stack(theta)),dict(
         root=r,parent=i,gap=old,seconds=float(sum(times)))
def plan():
    q={tag(r,i):Task("mx_typlan.py",(r,i),files=FILES) for r,i in POP}
    q["summary"]=Task("mx_typlan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"locks.csv",a)
        result(dict(n=len(POP),order=max(x["gap"]for x in a),predict=len(POP)*len(SPEC)*len(MECH)*len(POLICY)*len(RULES),
                  rules=RULES))
    else:
        r,i=map(int,sys.argv[1:])
        a,c=run(r,i,init())
        np.savez(out/"forecast.npz",**a);result(c)
