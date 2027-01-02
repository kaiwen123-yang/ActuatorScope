"""Architecture comparison on entirely new physical parents with an unobserved drive change."""
from tn_arm import init,context,solve,plant,np,METHODS
from mx_tlfit import F,TOP,DIR,Task,verify,dep,result,receipt,Path,json,os,sys,export
from dx_rate import VF
from tl_plant import pack
import time
ROOTS=(4870031,4870032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
SPEC=tuple((h,rep,den)for h in (0,1)for rep in (0,1)for den in (2,4))
F0=tuple(dict.fromkeys(F+VF+("mx_tlfit.py","tm_program.py","tn_arm.py","tn_solver.py","tn_kin.py","mx_tnplan.py",
     "dx_rate.py","mx_policy.py","dx_fast.cpp","dx_spline.py","dx_online.py","mx_tmux.sh",
      TOP/"experiments/r39/tn_design.md",DIR/"tlfit/summary/done.json",DIR/"tlfit/normalize/done.json",
      *receipt("coupled"),*receipt("direct"))))
def tag(r,i):return "p%d_%d"%(r,i)
def plan():
    q={tag(r,i):Task("mx_tnplan.py",(r,i),files=F0)for r,i in POP}
    q["summary"]=Task("mx_tnplan.py",("summary",),tuple(q));return q
def run(r,i):
    nets=init();rows=[];times=[]
    for h,rep,den in SPEC:
        d,co=context(r,i,h,den,rep=rep)
        t=time.perf_counter()
        a=solve(d,co,nets)
        times.append(time.perf_counter()-t)
        rows.append(a)
    v=pack(rows)
    for h in (0,1):
        for k in (0,1):
            j=h*4+k
            np.testing.assert_array_equal(v["prefix"][j,:15],v["prefix"][j+2,:15])
            np.testing.assert_array_equal(v["cmd"][j],v["cmd"][j+2])
    assert not v["delta"][...,:24,:].any()
    plant.robot.cache_clear()
    return v,dict(root=r,i=i,seconds=float(sum(times)),peak=float(abs(v["delta"]).max()),
         solved=(v["proof"][...,2]>0.).sum(0).tolist(),fallback=(v["proof"][...,1]==2.).sum(0).tolist())
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),methods=METHODS,conditions=len(SPEC),peak=max(t["peak"]for t in a),
                 candidate_s=np.median([t["seconds"]/len(SPEC)for t in a]),
                 solved=np.sum([t["solved"]for t in a],0).tolist(),fallback=np.sum([t["fallback"]for t in a],0).tolist()))
    else:
        v,b=run(*map(int,sys.argv[1:]))
        np.savez(out/"plans.npz",**v);result(b)
