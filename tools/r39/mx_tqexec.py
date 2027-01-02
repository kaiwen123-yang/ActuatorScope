from mx_tqplan import (F,ALL,RULES,POP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys,plant)
from tn_arm import replay
from mx_tnexec import statistics
from tq_control import passage,material,START
TESTS=(("neural_twice","classic_twice"),("neural_twice","neural_once"),("neural_twice","direct_twice"),
      ("neural_once","classic_once"),("classic_twice","classic_once"),("direct_twice","direct_once"),
      ("neural_late","classic_late"),("neural_twice","neural_late"))
def run(r,i,p):
    values=[];count=0;gap=0.;second=0.
    for j,(h,rep,den)in enumerate(SPEC):
        b={k:z[j]for k,z in p.items()}
        tr,profile,gain=material(r,i,"brake",h,"dev")
        y,n,g=replay(r,i,h,den,b,rep=rep);count+=n;gap=max(gap,g)
        for slot,name in enumerate(("hold","classic_twice","neural_twice","direct_twice")):
            w=b["cmd"]+b["delta"][ALL.index(name)]
            seen=passage(tr,profile,gain,r,i,den,rep,w)["obs"]
            target=b["feedback"][slot-1]if slot else b["blank"]
            second=max(second,float(abs(seen-target).max()))
        values.append(y)
    plant.robot.cache_clear()
    assert max(gap,second)<1.e-12
    return np.stack(values),dict(root=r,parent=i,calls=count,first=gap,second=second)
def plan():
    f=F+("mx_tqexec.py","tc_score.py",DIR/"tqplan/summary/done.json")
    q={tag(r,i):Task("mx_tqexec.py",(r,i),files=f+(DIR/"tqplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tqexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[];c=[]
        for r,i in POP:
            p=dep(tag(r,i))
            with np.load(p/"actual.npz")as f:a.append(f["y"])
            c.append(json.loads((p/"result.json").read_text()))
        z=statistics(np.stack(a),ALL,POP,TESTS)
        for k,q in z.items():export(out/(k+".csv"),q)
        result(dict(n=len(a),logical=len(a)*len(ALL)*len(SPEC),calls=sum(f["calls"]for f in c),
               gap=max(max(f["first"],f["second"])for f in c)))
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"tqplan"/tag(r,i))/"choice.npz")as f:p=dict(f)
        y,c=run(r,i,p)
        np.savez(out/"actual.npz",y=y);result(c)
