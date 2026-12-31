"""Forecast and action selection stay disjoint from evaluation. No planned action is edited here."""
from mx_yoplan import *
from mx_ylexec import play,reference,load_control,weigh
LABELS=tuple("ref_"+k for k in REFS)+POL
EX=F+("mx_yoexec.py","mx_ylexec.py","mx_yhexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py",
      DIR/"yoplan/summary/done.json")
def run(r,i,out):
    m=load_control(["fuse"]);w=weigh();d=read(r,i)
    with np.load(verify(entry(r,i))/(tag(r,i)+".npz"))as p:alpha=p["alpha"]
    u=policy(d,alpha);assert tuple(u[-1])==POL
    x,ref=reference(r,i,m,w,d)
    v,z=play(r,i,m,w,u,x)
    np.savez(out/"scores.npz",y=np.concatenate((x[0],v["y"]),2),errors=v["errors"],changed=v["changed"])
    z["calls"]+=ref;z["logical"]+=len(REFS)*12;result(z)
def plan():
    q={tag(r,i):Task("mx_yoexec.py",(r,i),files=EX+(asset(r,i),entry(r,i)/"done.json"))for r,i in POP}
    q["summary"]=Task("mx_yoexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),conditions=sum(x["logical"]for x in a),calls=sum(x["calls"]for x in a),methods=len(LABELS),
               gap=max(x["gap"]for x in a),lead=max(x["lead"]for x in a)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
