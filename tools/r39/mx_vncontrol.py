"""Third panel. Tail is unchanged, strict is a separate paired control with an explicit finite check against continuation."""
from mx_vnbase import *
from mx_vbfit import FF,receipt
from mx_yadirect import bound
from vd_live import bank
from vi_direct import solve,branch,evaluate,simulate,cost
from qx_stats import export
from dx_contactctl import joint_contact
from scipy.stats import binomtest
VM=("tail","strict","guarded","tiny")
VF=tuple(dict.fromkeys(F+FF+("mx_vnbase.py","vi_direct.py","vd_world.py","vd_plan.py","vd_live.py","mx_vncontrol.py",
   "mx_yadirect.py","yc_feedback.py","dx_contactctl.py","dx_phase.py","dx_surrogate.py","dx_rate.inc","dx_contact_step.cpp","qx_stats.py",
   *receipt("paired"),DIR/"vnbase/summary/done.json")))
def checked(context,g,old,guard=True):
    a,info=solve(context,g,old,guard)
    if not info[1]:return a,info
    worlds,past=context
    delta=[]
    for w in worlds:
        u=simulate(w,trace=True)["history"][::50,6:12].copy()
        def read(v):
            z=(T@v).reshape(39,6)[w["first"]-25:]
            return cost(evaluate(w,u,z,False),past)[0]
        delta.append(read(a)-read(old))
    v=np.stack(delta).max(0)
    if v[:2].max()< -1.e-7 and v[2:].max()<=1.e-7:return a,info
    info=info.copy();info[1]=0.;info[6]=0.
    return old,info
strict=bound(branch,solve=checked)
def run(r,i,d,b,views=3,dens=(2,4),reps=2):
    m,w,n=b;s=sw_sample(r,i);rows=[];gap=0.;oldcheck=0.;same=0.
    for h,weights in enumerate(w[:views]):
        for rep in range(reps):
            for den in dens:
                a=[]
                for k in VM:
                    mode=({24:True,32:True}if k=="guarded"else {}if k=="tiny"else {32:True})
                    scale=.36 if k=="tiny"else 1.
                    v=(strict if k=="strict"else branch)(s,r,i,m,weights[0],n["paired"],den,rep,
                      d["alpha"][h,0]*scale,d["joint_M"][h].astype(float),d["raw"][h].astype(float),mode)
                    v["active"]=int(len(mode)>0 and v["stats"][-1,6]>1.e-10);del v["stats"];a.append(v)
                t=packseq(a)
                gap=max(gap,float(abs(t["u"][0,:38]-t["u"][1,:38]).max()))
                assert t["active"][1]<=t["active"][0]
                if t["active"][1]:same=max(same,float(abs(t["u"][0]-t["u"][1]).max()))
                rows.append(t)
    plant.robot.cache_clear();v=packseq(rows)
    assert gap<1.e-9 and same<1.e-9 and all(np.isfinite(a).all()for a in v.values())
    return {k:a.reshape(views,-1,*a.shape[1:])for k,a in v.items()},dict(i=i,r=r,n=len(rows)*len(VM),gap=gap,same=same)
def plan():
    q={tag(r,i):Task("mx_vncontrol.py",(r,i),files=VF+(DIR/"vnbase"/group(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_vncontrol.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),calls=sum(v["n"]for v in a),same=max(v["same"]for v in a),gap=max(v["gap"]for v in a)))
    else:
        r,i=map(int,sys.argv[1:]);v,t=run(r,i,read(r,i),bank());np.savez(out/"trial.npz",**v);result(t)
