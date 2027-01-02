"""Development execution. Reproduce the original baseline first, then replay all synchronized deviations."""
from mx_tcplan import (CF,DEV,DIR,asset,tag,read,verify,dep,Task,result,os,sys,json,Path,np,control,KIND,T)
from mx_yhexec import play
from zk_io import load_control,weigh
from mx_ujref import METHODS
from qx_stats import export
EFILES=CF+("mx_tcexec.py","mx_yhexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py","zk_io.py",
           DIR/"tcplan/summary/done.json",DIR/"tbref/summary/done.json")
def old(r,i):
    with np.load(verify(DIR/"tbref"/tag(r,i))/"scores.npz")as f:return dict(f)
def plans(r,i):
    with np.load(verify(DIR/"tcplan"/tag(r,i))/"plan.npz")as f:return dict(f)
def policy(d,alpha,names):
    b={k:control(d,alpha[:,j])for j,k in enumerate(names)}
    return d["cmd"],d["raw"].astype(float),b
def run(r,i):
    q=old(r,i)
    d=read(r,i,("cmd","raw","joint_M"))
    v=plans(r,i);alpha=v["alpha"]
    a,z=play(r,i,load_control(["fuse"]),weigh(),policy(d,alpha,KIND),(q["y"],q["wire"]))
    gap=float(abs(a["y"][:,:,0]-q["y"][:,:,METHODS.index("coarse")]).max())
    dg=float(abs(a["changed"][:,:,0]-q["changed"][:,:,0]).max())
    assert max(gap,dg)<1.e-8
    return a,dict(z,same=gap,wire=dg)
def plan():
    v={tag(r,i):Task("mx_tcexec.py",(r,i),files=EFILES+(asset(r,i),
            DIR/"tbref"/tag(r,i)/"done.json",DIR/"tcplan"/tag(r,i)/"done.json"))for r,i in DEV}
    v["summary"]=Task("mx_tcexec.py",("summary",),tuple(v))
    return v
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in DEV]
        export(out/"checks.csv",a)
        result(dict(n=len(a),variants=KIND,calls=sum(t["calls"]for t in a),logical=sum(t["logical"]for t in a),
                    gap=max(max(t["same"],t["wire"],t["gap"],t["lead"])for t in a)))
    else:
        a,z=run(*map(int,sys.argv[1:]))
        np.savez(out/"path.npz",**a)
        result(z)
