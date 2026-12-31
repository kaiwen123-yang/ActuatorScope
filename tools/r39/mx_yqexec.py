"""Scores are downstream of both sets of signed controls."""
from mx_yqplan import *
from mx_ylexec import play,reference,load_control,weigh
from qx_stats import export
LABELS=tuple("ref_"+k for k in REFS)+POL
EX=F+("mx_yqexec.py","mx_ylexec.py","mx_yhexec.py","yc_feedback.py","zk_io.py","dx_contactctl.py",
   DIR/"yqplan/summary/done.json")
def run(r,i,out):
    d=read(r,i);m=load_control(["fuse"]);w=weigh()
    alpha=np.load(verify(dest(r,i))/(tag(r,i)+".npz"))["alpha"]
    u=policy(d,alpha);assert tuple(u[-1])==POL
    x,count=reference(r,i,m,w,d)
    q,v=play(r,i,m,w,u,x)
    np.savez(out/"scores.npz",y=np.concatenate((x[0],q["y"]),2),errors=q["errors"],changed=q["changed"])
    v["calls"]+=count;v["logical"]+=12*len(REFS);result(v)
def plan():
    q={tag(r,i):Task("mx_yqexec.py",(r,i),files=EX+(asset(r,i),dest(r,i)/"done.json"))for r,i in POP}
    q["summary"]=Task("mx_yqexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(POP),methods=len(LABELS),calls=sum(q["calls"]for q in x),logical=sum(q["logical"]for q in x),
           lead=max(q["lead"]for q in x),gap=max(q["gap"]for q in x)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
