"""Same reference and shadow laws as YL. Keep zeros and risk cases."""
from mx_vcbase import *
from mx_ylexec import reference,load_control,weigh,play,REFS
METHODS=(*REFS,"coarse","no_model")
FILES=F+("mx_vcbase.py","mx_ylexec.py","mx_yhexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py","zk_io.py",DIR/"vcbase/summary/done.json")
def run(r,i,d):
    m=load_control(["fuse"]);w=weigh();p={}
    for j,k in enumerate(METHODS[-2:]):
        a=d["alpha"][:,j]
        sensor=d["K"][:,:,49:]if j else d["joint_M"]
        p[k]=((a@T.T).reshape(3,39,6),np.einsum("hlxa,ha->hlx",sensor.astype(float),a),"full")
    f,count=reference(r,i,m,w,d)
    v,b=play(r,i,m,w,(d["cmd"],d["raw"].astype(float),p),f)
    b["calls"]+=count;b["logical"]+=12*len(REFS)
    return dict(y=np.concatenate((f[0],v["y"]),2),wire=f[1],error=v["errors"],changed=v["changed"]),b
def plan():
    q={tag(r,i):Task("mx_vcref.py",(r,i),files=FILES+(DIR/"vcbase"/group(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_vcref.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),methods=METHODS,logical=sum(q["logical"]for q in a),calls=sum(q["calls"]for q in a),
                    lead=max(q["lead"]for q in a),gap=max(q["gap"]for q in a)))
    else:
        r,i=map(int,sys.argv[1:]);d,b=run(r,i,read(r,i));np.savez(out/"scores.npz",**d);result(b)
