"""Execute only after every additional braking command has been signed."""
from mx_ttplan import (FILES,POP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys,NAMES,plant,RULES)
from tt_repair import execute
from mx_tnexec import statistics
TESTS=(("neural_stale","neural_once"),("neural_warm","neural_again"),("neural_twice","neural_stale"),
       ("neural_warm","classic_warm"),("neural_warm","direct_warm"),
       *((m+"_"+a,m+"_"+b)for m in RULES for a,b in
           (("twice","warm"),("warm","once"),("again","stale"),("warm","stale"))),
       *((m+"_"+a,m+"_"+b)for m in ("classic","direct") for a,b in
           (("stale","once"),("warm","again"),("twice","stale"))))
def plan():
    f=FILES+(DIR/"ttplan/summary/done.json",)
    q={tag(r,i):Task("mx_ttexec.py",(r,i),files=f+tuple(DIR/g/tag(r,i)/"done.json" for g in ("tqplan","tqexec","ttplan")))for r,i in POP}
    q["summary"]=Task("mx_ttexec.py",("summary",),tuple(q))
    return q
def run(r,i,scheme=None,indices=None):
    with np.load(verify(DIR/"tqplan"/tag(r,i))/"choice.npz")as f:p=dict(f)
    with np.load(verify(DIR/"tqexec"/tag(r,i))/"actual.npz")as f:y=f["y"]
    if scheme is None:
        with np.load(verify(DIR/"ttplan"/tag(r,i))/"update.npz")as f:scheme=dict(f)
    a=[];calls=0;g=0.
    for j in range(len(SPEC))if indices is None else indices:
        sc={k:z[len(a)]for k,z in scheme.items()}
        ys,n,err=execute(r,i,*SPEC[j],{k:z[j]for k,z in p.items()},y[j],sc)
        a.append(ys);calls+=n;g=max(g,err)
    plant.robot.cache_clear()
    return np.stack(a),dict(root=r,parent=i,calls=calls,gap=g)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[];check=[]
        for r,i in POP:
            p=dep(tag(r,i))
            with np.load(p/"actual.npz")as f:a.append(f["y"])
            check.append(json.loads((p/"result.json").read_text()))
        y=np.stack(a)
        assert y.shape==(len(POP),len(SPEC),len(NAMES),56) and np.isfinite(y).all()
        z=statistics(y,NAMES,POP,TESTS)
        for k,q in z.items():export(out/(k+".csv"),q)
        result(dict(n=len(a),logical_new=len(a)*len(SPEC)*10,calls=sum(c["calls"]for c in check),
                   gap=max(t["gap"]for t in check)))
    else:
        v,c=run(*map(int,sys.argv[1:]));np.savez(out/"actual.npz",y=v);result(c)
