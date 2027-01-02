"""Four new development roots for the fixed observer 2x2 ablation with unchanged motion authority."""
from mx_taeplan import FILES,TOP,DIR,Task,tag,verify,dep,result,export,Path,np,json,os,sys,SPEC
from mx_tufit import paths
from tag_system import generate,VERSIONS,NAMES
ROOTS=tuple(range(4990031,4990035))
POP=tuple((r,i)for r in ROOTS for i in range(96))
F=FILES+("tag_system.py","mx_tagplan.py","mx_tagexec.py","mx_taeplan.py","mx_taeexec.py",
        TOP/"experiments/r39/tag_plan.md",DIR/"taeexec/summary/done.json",
        *(p/"done.json"for k in ("plain","uncross","state")for p in paths(k)))
def plan():
    q={tag(r,i):Task("mx_tagplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_tagplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"cases.csv",a)
        result(dict(n=len(a),methods=NAMES,cells=len(a)*len(SPEC)))
    else:
        r,i=map(int,sys.argv[1:])
        v=generate(r,i,spec=SPEC)
        np.savez(out/"plans.npz",**v)
        result(dict(root=r,parent=i,peak=float(abs(v["wire"]).max())))
