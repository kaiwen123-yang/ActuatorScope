"""Independent 463 panel. Preserve every old trajectory as an equal-budget comparator."""
from mx_vibase import *
from vd_live import bank
from mx_vbfit import FF,receipt
from vi_direct import branch
from qx_stats import export
NAMES=("once","guarded","tail","neutral","tiny","tiny_guard")
OPTS=({24:True},{24:True,32:True},{32:True},{24:False,32:False},{},{24:True,32:True})
VI=tuple(dict.fromkeys(F+FF+("mx_vibase.py","vi_direct.py","vd_world.py","vd_plan.py","vd_live.py","mx_vicontrol.py","yc_feedback.py",
        "zk_io.py","dx_contactctl.py","dx_surrogate.py","dx_rate.inc","dx_contact_step.cpp","qx_stats.py",
        TOP/"experiments/r39/vi_refine.md",*receipt("paired"),DIR/"vibase/summary/done.json")))
def run(r,i,b,d,reps=2,dens=(2,4),nh=3):
    m,weights,nets=b;s=sw_sample(r,i);rows=[];prefix=0.;over=0.
    for h,w in enumerate(weights[:nh]):
        for rep in range(reps):
            for den in dens:
                cases=[]
                for name,times in zip(NAMES,OPTS):
                    alpha=d["alpha"][h,0]*(.36 if name.startswith("tiny")else 1.)
                    z=branch(s,r,i,m,w[0],nets["paired"],den,rep,alpha,d["joint_M"][h].astype(float),d["raw"][h].astype(float),times)
                    note=np.zeros((2,8))
                    for k,x in zip(times,z["stats"]):note[int(k==32)]=x
                    z["stats"]=note;cases.append(z)
                    over=max(over,float(abs(T@z["coeff"]).max()-abs(T@alpha).max()))
                q=packseq(cases)
                prefix=max(prefix,float(abs(q["u"][0,:38]-q["u"][1,:38]).max()),float(abs(q["u"][:,:30]-q["u"][:1,:30]).max()))
                rows.append(q)
    plant.robot.cache_clear();x=packseq(rows)
    assert all(np.isfinite(a).all()for a in x.values())and prefix<1.e-10 and over<=1.1e-10
    return {k:v.reshape(nh,-1,*v.shape[1:])for k,v in x.items()},dict(n=len(rows)*len(NAMES),prefix=prefix,over=over)
def plan():
    q={tag(r,i):Task("mx_vicontrol.py",(r,i),files=VI+(DIR/"vibase"/group(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_vicontrol.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        d=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(d),calls=sum(x["n"]for x in d),prefix=max(x["prefix"]for x in d),over=max(x["over"]for x in d)))
    else:
        r,i=map(int,sys.argv[1:]);q,c=run(r,i,bank(),read(r,i));np.savez(out/"controls.npz",**q);result(c)
