"""Frozen comparison group for the two development roots only. No score feeds back into input generation."""
from mx_tbbase import DEV,TF,asset,tag,read,DIR,Path,json,os,sys,Task,dep,result,np
from mx_ujref import run,METHODS
SRC=TF+("mx_tbref.py","mx_ujref.py","mx_ylexec.py","mx_yhexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py","zk_io.py",DIR/"tbbase/summary/done.json")
def plan():
    p={tag(r,i):Task("mx_tbref.py",(r,i),files=SRC+(asset(r,i),))for r,i in DEV}
    p["summary"]=Task("mx_tbref.py",("summary",),tuple(p))
    return p
if __name__=="__main__":
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in DEV]
        result(dict(n=len(a),methods=METHODS,logical=sum(q["logical"]for q in a),calls=sum(q["calls"]for q in a),
                    lead=max(q["lead"]for q in a),gap=max(q["gap"]for q in a)))
    else:
        r,i=map(int,sys.argv[1:]);assert (r,i)in DEV
        d,b=run(r,i,read(r,i))
        assert np.isfinite(d["y"]).all()
        np.savez(Path(os.environ["MX_OUT"])/"scores.npz",**d);result(b)
