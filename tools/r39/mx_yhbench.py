"""Reproduce the reference controls on 443 before scoring the direct-command plans."""
from mx_yhscene import *
from zk_io import episode,load_control,weigh
from zk_solve import wrap
def run(r,i,out):
    m=load_control(["fuse"]);weights=weigh();s=sw_sample(r,i);d=history(r,i,("references","cmd"))
    y=[];wires=[];calls=0
    for h,bag in enumerate(weights):
        for rep in (0,1):
            for den in (2,4):
                v=[];memo={};held=None
                for z in d["references"][h]:
                    if z.tobytes()not in memo:
                        x=episode(s,m,bag[0],r,i,0,wrap(z),sub=den,rep=rep)
                        if den==2:np.testing.assert_array_equal(d["cmd"][h],x["cmd"][:25])
                        if held is None:held=x["cmd"]
                        np.testing.assert_array_equal(held[:30],x["cmd"][:30])
                        memo[z.tobytes()]=x["y"];calls+=1
                    v.append(memo[z.tobytes()])
                y.append(np.stack(v));wires.append(held)
    y=np.stack(y).reshape(3,4,len(REFS),40)
    assert np.isfinite(y).all()
    np.savez(out/"base.npz",y=y,wire=np.stack(wires).reshape(3,4,64,6))
    result(dict(root=r,i=i,calls=calls))
def plan():
    q={tag(r,i):Task("mx_yhbench.py",(r,i),files=S+("mx_yhbench.py","zk_io.py","zk_solve.py",
        DIR/"yhscene/summary/done.json",DIR/"yhscene"/tag(r,i)/"done.json"))for r,i in POP}
    q["summary"]=Task("mx_yhbench.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(POP),methods=REFS,logical=len(POP)*12*len(REFS),calls=sum(v["calls"]for v in q)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
