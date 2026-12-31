"""Execute a signed plan bank. Live laws use the actual received sensor histories only."""
from mx_ylplan import *
from mx_yhexec import play
from zk_io import episode,weigh,load_control
from zk_solve import wrap
LABELS=tuple("ref_"+k for k in REFS)+POL
SOURCE=F+("mx_ylexec.py","mx_yhexec.py","yc_feedback.py","dx_phase.py","dx_contactctl.py","zk_io.py",
    DIR/"ylplan/summary/done.json")
def reference(r,i,m,weights,d):
    s=sw_sample(r,i);hold=[];rows=[];calls=0
    for h,w in enumerate(weights):
        for rep in (0,1):
            for den in (2,4):
                base=None;line=[];memo={}
                for a in d["references"][h]:
                    k=a.tobytes()
                    if k not in memo:
                        q=episode(s,m,w[0],r,i,0,wrap(a),sub=den,rep=rep)
                        if den==2:np.testing.assert_array_equal(q["cmd"][:25],d["cmd"][h])
                        if base is None:base=q["cmd"]
                        np.testing.assert_array_equal(q["cmd"][:30],base[:30])
                        memo[k]=q["y"];calls+=1
                    line.append(memo[k])
                rows.append(line);hold.append(base)
    return (np.array(rows).reshape(3,4,len(REFS),40),np.array(hold).reshape(3,4,64,6)),calls
def run(r,i,out):
    m=load_control(["fuse"]);w=weigh();d=read(r,i)
    alpha=np.load(verify(DIR/"ylplan"/tag(r,i))/"plans.npz")["alpha"]
    p=policy(d,alpha);assert tuple(p[-1])==POL
    f,count=reference(r,i,m,w,d)
    z,s=play(r,i,m,w,p,f)
    np.savez(out/"control.npz",y=np.concatenate((f[0],z["y"]),2),errors=z["errors"],changed=z["changed"],hold=f[1])
    s["calls"]+=count;s["logical"]+=12*len(REFS);result(s)
def plan():
    q={}
    for r,i in POP:
        t=tag(r,i)
        q[t]=Task("mx_ylexec.py",(r,i),files=SOURCE+(asset(r,i),DIR/"ylplan"/t/"done.json"))
    q["summary"]=Task("mx_ylexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(x),methods=len(LABELS),calls=sum(q["calls"]for q in x),logical=sum(q["logical"]for q in x),
            gap=max(v["gap"]for v in x),lead=max(v["lead"]for v in x)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
