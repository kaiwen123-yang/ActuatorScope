"""Outcome-only replay of all 443 controls. Score with no intervention, lagged repair, and perfect-hold separation."""
from mx_yhplan import *
from mx_yhscene import REFS
from yc_feedback import evaluate,privileged
from yh_policy import strategy
from zk_io import load_control,weigh
EXTRA=("static_update","no_feedback","physical_packet","ideal_hold","zero")
POL=MODES+EXTRA
F=H+("mx_yhexec.py","mx_yhbench.py","yc_feedback.py","yh_policy.py","dx_phase.py","dx_contactctl.py",
      DIR/"yhplan/summary/done.json",DIR/"yhbench/summary/done.json")
def original(r,i):
    with np.load(verify(DIR/"yhbench"/tag(r,i))/"base.npz")as z:return z["y"],z["wire"]
def commands(r,i):
    with np.load(verify(DIR/"yhplan"/tag(r,i))/"plan.npz")as f:a=f["alpha"]
    d=plans(r,i)
    x={}
    for k in POL:
        src=k if k in MODES else "robust"
        v=a[:,MODES.index(src)]
        if k=="zero":v=v*0.
        mode="blind"if k=="no_feedback"else "static"if k=="static_update"else "full"
        branch="physics"if k=="physical_packet"else strategy(src)
        M=d["K"][:,: ,49:]if branch=="physics"else d[branch+"_M"]
        x[k]=((v@T.T).reshape(3,39,6),np.einsum("htca,ha->htc",M.astype(float),v),mode)
    return d["cmd"],d["raw"].astype(float),x
def play(r,i,m,weights,policy,old):
    cmd,raw,x=policy
    y0,base=old
    s=sw_sample(r,i);labels=tuple(x)
    y=np.zeros((3,4,len(labels),40))
    e=np.zeros((3,4,len(labels),5));difference=np.zeros((3,4,len(labels),39,6),dtype="f")
    calls=0;gap=0.;prefix=0.
    for h,w in enumerate(weights):
        w=w[0]
        for l,(rep,den)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            memo={};held=base[h,l]
            for j,k in enumerate(labels):
                Z,D,mode=x[k];z,g=Z[h],D[h]
                if k=="ideal_hold":
                    metric,u=privileged(s,m,w,r,i,den,rep,held,z);b=held;defect=0.;calls+=1
                else:
                    index=z.tobytes(),g.tobytes(),mode
                    if index not in memo:
                        memo[index]=evaluate(s,m,w,r,i,0,den,rep,z,g,raw[h],mode)
                        calls+=1
                    q=memo[index];metric=q["y"];b=q["base"];u=q["cmd"];defect=q["defect"]
                    if not z.any():gap=max(gap,float(abs(u-held).max()),float(abs(metric-y0[h,l,0]).max()))
                if den==2:np.testing.assert_array_equal(cmd[h],u[:25])
                prefix=max(prefix,float(abs(u[:30]-held[:30]).max()))
                y[h,l,j]=metric;v=u[25:]-held[25:]
                difference[h,l,j]=v
                e[h,l,j]=[abs(z).max(),abs(v).max(),np.sqrt(np.mean((v-z)**2)),np.sqrt(np.mean((b[25:]-held[25:])**2)),defect]
    assert gap<1.e-10 and prefix==0. and np.isfinite(y).all()and np.isfinite(e).all()
    return dict(y=y,errors=e,changed=difference),dict(root=r,i=i,gap=gap,lead=prefix,calls=calls,logical=len(labels)*12)
def run(r,i,out):
    actions=commands(r,i)
    x,k=play(r,i,load_control(["fuse"]),weigh(),actions,original(r,i))
    np.savez(out/"closed.npz",**x);result(k)
def plan():
    q={}
    for r,i in POP:
        t=tag(r,i)
        f=F+asset(r,i)+(DIR/"yhplan"/t/"done.json",DIR/"yhbench"/t/"done.json")
        q[t]=Task("mx_yhexec.py",(r,i),files=f)
    q["summary"]=Task("mx_yhexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(rows),methods=len(POL),logical=sum(q["logical"]for q in rows),calls=sum(q["calls"]for q in rows),
                gap=max(q["gap"]for q in rows),lead=max(q["lead"]for q in rows)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
