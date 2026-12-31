"""Actual-density, branch-local playback. The records used in proposal selection must equal the arrived packets."""
from mx_ykplan import *
from zk_io import load_control,weigh,episode
from zk_solve import wrap
from yc_feedback import evaluate
LABELS=tuple("ref_"+k for k in REFS)+POL
EX=S+("mx_ykexec.py","yc_feedback.py","zk_io.py","dx_phase.py","dx_contactctl.py",DIR/"ykplan/summary/done.json")
def policy(r,i):
    with np.load(verify(DIR/"ykplan"/tag(r,i))/"plans.npz")as p:a=p["alpha"];b=p["M"]
    z=(a@T.T).reshape(3,4,len(POL),39,6)
    d=history(r,i,("cmd","references","arrivals","raw"))
    return z,b,d
def run(r,i,out):
    z,drift,d=policy(r,i);s=sw_sample(r,i);m=load_control(["fuse"])
    metrics=[];error=[];logs=[];count=0;before=0.;identity=0.
    for h,w in enumerate(weigh()):
        for l,(rep,den)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            b=DENS.index(den)
            first=d["cmd"][b,h]
            y=[];ref={};base=None
            for a in d["references"][b,h]:
                k=a.tobytes()
                if k not in ref:
                    v=episode(s,m,w[0],r,i,0,wrap(a),sub=den,rep=rep)
                    if base is None:base=v["cmd"]
                    np.testing.assert_array_equal(first,v["cmd"][:25])
                    np.testing.assert_array_equal(base[:30],v["cmd"][:30])
                    ref[k]=v["y"];count+=1
                y.append(ref[k])
            v=d["raw"][b,h].astype(float);memo={};e=[];q=[]
            for j,k in enumerate(POL):
                change=z[h,l,j];M=drift[h,l,j];mode="blind"if k=="blind"else"full"
                ix=change.tobytes(),M.tobytes(),mode
                if ix not in memo:
                    u=evaluate(s,m,w[0],r,i,0,den,rep,change,M,v,mode,True)
                    np.testing.assert_array_equal(u["cmd"][:30],base[:30])
                    extra=np.column_stack((u["cmd"][25:30],u["packets"][25:30]))
                    before=max(before,float(abs(extra-d["arrivals"][b,h,rep]).max()))
                    memo[ix]=u;count+=1
                u=memo[ix];y.append(u["y"])
                if not change.any():
                    identity=max(identity,float(abs(u["y"]-y[0]).max()),float(abs(u["cmd"]-base).max()))
                a=u["cmd"][25:]-base[25:]
                e.append([abs(change).max(),abs(a).max(),np.sqrt(np.mean((a-change)**2)),np.sqrt(np.mean((u["base"][25:]-base[25:])**2)),u["defect"]])
                q.append(a)
            metrics.append(y);error.append(e);logs.append(q)
    y=np.asarray(metrics).reshape(3,4,len(LABELS),40)
    e=np.asarray(error).reshape(3,4,len(POL),5)
    assert max(before,identity)<1.e-10 and np.isfinite(y).all()and np.isfinite(e).all()
    np.savez(out/"scores.npz",y=y,errors=e,cmd=np.array(logs,dtype="f").reshape(3,4,len(POL),39,6))
    result(dict(r=r,i=i,calls=count,gap=identity,lead=before,logical=len(LABELS)*12))
def plan():
    q={tag(r,i):Task("mx_ykexec.py",(r,i),files=EX+asset(r,i)+(DIR/"ykplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_ykexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),methods=len(LABELS),logical=sum(x["logical"]for x in a),calls=sum(x["calls"]for x in a),
             lead=max(x["lead"]for x in a),gap=max(x["gap"]for x in a)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
