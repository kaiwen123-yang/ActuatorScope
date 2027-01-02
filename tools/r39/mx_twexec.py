"""Execute all signed directions on the nonlinear device and re-read every feedback prefix."""
from mx_twplan import FILES,POP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys,NAMES,plant,RULES
from tn_arm import replay
from tq_control import passage,material
from tt_columns import statistics
TESTS=(("neural_stops","neural_plain"),("neural_both","neural_stops"),
      ("neural_effort","neural_plain"),("neural_both","neural_plain"),
      *((r+"_"+a,r+"_"+b)for r in ("direct","classic") for a,b in
           (("stops","plain"),("effort","plain"),("both","plain"),("both","stops"))),
      *(("neural_"+v,k+"_"+v) for k in ("direct","classic")for v in ("plain","stops","effort","both")))
def run(r,i,p,group="dev",indices=range(len(SPEC))):
    a=[];checks=0.;calls=0
    for l,j in enumerate(indices):
        h,rep,den=SPEC[j];b={k:z[l]for k,z in p.items()}
        y,n,g=replay(r,i,h,den,b,case=group,rep=rep)
        tr,f,kp=material(r,i,"brake",h,group)
        for z,v in zip(b["delta"][1:],b["feedback"]):
            seen=passage(tr,f,kp,r,i,den,rep,b["cmd"]+z)["obs"]
            checks=max(checks,float(abs(v-seen).max()),g)
        a.append(y);calls+=n
    plant.robot.cache_clear()
    assert checks<1.e-12
    return np.stack(a),dict(parent=i,root=r,gap=checks,calls=calls)
def plan():
    f=FILES+(DIR/"twplan/summary/done.json",)
    q={tag(r,i):Task("mx_twexec.py",(r,i),files=f+(DIR/"twplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_twexec.py",("summary",),tuple(q))
    return q
def report(out):
    data=[];c=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"actual.npz")as f:data.append(f["y"])
        c.append(json.loads((p/"result.json").read_text()))
    q=statistics(np.stack(data),NAMES,POP,TESTS)
    for k,v in q.items():export(out/(k+".csv"),v)
    result(dict(n=len(POP),logical=len(POP)*len(SPEC)*len(NAMES),
           executed=sum(d["calls"] for d in c),max_gap=max(d["gap"]for d in c)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"twplan"/tag(r,i))/"choice.npz")as f:p=dict(f)
        y,c=run(r,i,p)
        np.savez(out/"actual.npz",y=y);result(c)
