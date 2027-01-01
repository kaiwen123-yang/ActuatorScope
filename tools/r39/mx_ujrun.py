"""Full issued trajectory for two budgets and the original synchronized control."""
from mx_ujbase import *
from uj_core import prepare,apply
from mx_vbfit import FF,receipt,models
from zk_io import load_control,weigh
from qx_stats import export
U=("single","double","tiny","small_double")
J=tuple(dict.fromkeys(F+FF+("mx_ujrun.py","mx_ujbase.py","uj_core.py","vi_direct.py","vb_signal.py","ue_budget.py","ub_roll.py","mx_ucnet.py",
   "vd_world.py","vd_plan.py","yc_feedback.py","zk_io.py","dx_contactctl.py","qx_stats.py","mx_uggrade.py",
    TOP/"experiments/r39/uj_direct.md",DIR/"ujbase/summary/done.json",DIR/"uggrade/summary/done.json",*receipt("paired"))))
def run(r,i,d):
    b=models("paired");m=load_control(["fuse"]);weights=weigh();s=sw_sample(r,i)
    stats=[];gap=0.;over=0.;calls=0;allq=[];signals=[];schedule=[]
    for h,w in enumerate(weights):
        x=d["alpha"][h,0];M=d["joint_M"][h].astype(float);R=d["raw"][h].astype(float)
        for rep in (0,1):
            for den in (2,4):
                plans,meta,a0=prepare(s,r,i,m,w[0],b,den,rep,x,M,R)
                smaller=.36*x
                small,smeta,aslow=prepare(s,r,i,m,w[0],b,den,rep,smaller,M,R,False)
                plan=np.stack((plans[0],plans[1],smaller,small[0]))
                vals=[];cmd=[];seen={}
                for j,q in enumerate(plan):
                    old=x if j<2 else smaller
                    key=old.tobytes(),q.tobytes()
                    if key not in seen:
                        seen[key]=apply(s,r,i,m,w[0],den,rep,old,q,M,R)
                        calls+=1
                    y,u=seen[key]
                    gap=max(gap,float(abs(u[:33]-(a0 if j<2 else aslow)).max()))
                    over=max(over,float(abs(T@q).max()-abs(T@old).max()))
                    vals.append(y);cmd.append(u)
                gap=max(gap,float(abs(cmd[0][:38]-cmd[1][:38]).max()),float(abs(cmd[2][:38]-cmd[3][:38]).max()))
                allq.append(vals);signals.append(cmd);schedule.append(plan);stats.append(np.vstack((meta,np.zeros((1,9)),smeta)))
    plant.robot.cache_clear()
    assert gap<1.e-8 and over<1.1e-10 and np.isfinite(allq).all()
    return dict(scores=np.array(allq),commands=np.array(signals),stats=np.array(stats),plans=np.array(schedule)),dict(r=r,i=i,calls=calls,gap=gap,over=over)
def plan():
    q={tag(r,i):Task("mx_ujrun.py",(r,i),files=J+(DIR/"ujbase"/group(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_ujrun.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),calls=sum(q["calls"]for q in a),logical=len(a)*12*len(U),gap=max(q["gap"]for q in a),over=max(q["over"]for q in a)))
    else:
        r,i=map(int,sys.argv[1:]);x,v=run(r,i,read(r,i));np.savez(out/"actual.npz",**x);result(v)
