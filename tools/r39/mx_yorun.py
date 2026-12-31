"""Replay exclusively the corrected complete graph. The failed graph is deliberately not a dependency."""
from mx_yofixed import *
from mx_yoexec import LABELS,run as execute
run=bound(execute,entry=entry)
GF=FF+("mx_yoexec.py","mx_yorun.py","mx_ylexec.py","mx_yhexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py",
       DIR/"yofixed/summary/done.json")
def plan():
    q={tag(r,i):Task("mx_yorun.py",(r,i),files=GF+(asset(r,i),entry(r,i)/"done.json"))for r,i in POP}
    q["summary"]=Task("mx_yorun.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),conditions=sum(x["logical"]for x in a),calls=sum(x["calls"]for x in a),methods=len(LABELS),
               gap=max(x["gap"]for x in a),lead=max(x["lead"]for x in a)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
