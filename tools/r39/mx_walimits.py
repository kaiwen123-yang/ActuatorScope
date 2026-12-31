"""How much does each relaxation buy with six matched future traces? No privileged matrix enters C."""
import numpy as np,os,sys,json,csv
from mx_zdlimits import solve,subspace,Geometry
from wa_fields import actual,parts,SOURCES,GROUP
from mx_flow import DIR,Task,verify,dep,result
from qx_stats import export
from pathlib import Path
F=SOURCES+("mx_zdlimits.py","qx_stats.py")
def pos(k,j):
    path=verify(DIR/"zsdata"/("p"+k+str(j//2*2)))
    with np.load(path/"legal.npz")as f:return f["q"][j%2]
def joint(G,Q,geo):
    errors=[]
    def S(x,early=False,e=None):
        y,*r=solve(x,not early,e)
        errors.append(r)
        return float(y)
    common=S(G)
    early_common=S(G,True)
    after=[];one=[];early=[];path=[];few=[]
    for k in range(2):
        after.append(S(G[k]))
        few.append(S(G[k,:2]))
        early.append(S(G[k],True))
        path.append(S(G[k],False,subspace(Q[k],geo,False)))
        one.append(min(S(v)for v in G[k]))
    known=min(after);relaxed=min(one)
    d=dict(shared=common,mechanism=known,two=min(few),future=relaxed,
         early=min(early),early_shared=early_common,no_pose=min(path))
    monotone=max(common-known,common-early_common,known-min(early),known-min(few),
             known-relaxed,min(path)-known,early_common-min(early))
    assert monotone<1.e-8 and common>=-1.e-8
    d.update(identification=known-common,configuration=known-min(path),timing=min(early)-known,
            uncertainty=relaxed-known,repetition=min(few)-known)
    return d,errors
def sweep(k,a,out):
    geo=Geometry(pos(k,a)[0,0]);rows=[];tests=[]
    for j in range(a,min(a+12,GROUP[k][1])):
        G=np.concatenate([actual(k,j,t)for t in range(3)],1)
        z,e=joint(G,pos(k,j),geo)
        tests.extend(e);rows.append(dict(split=k,parent=j,**z))
    export(out/"raw.csv",rows)
    result(dict(n=len(rows),lp=len(tests),gap=list(np.max(tests,0))))
def names():return [(k,i)for k in ("cal","dev")for i in range(0,GROUP[k][1],12)]
def close(out):
    t=[];rows=[];b=[]
    rng=np.random.default_rng(62805)
    for k,a in names():
        src=dep(k+str(a));b.append(json.loads((src/"result.json").read_text()))
        with open(src/"raw.csv")as f:t.extend(list(csv.DictReader(f)))
    for k,group in (("cal","all"),("dev","all"),("dev","known"),("dev","new")):
        v=[q for q in t if q["split"]==k and(group=="all"or((int(q["parent"])%4<2)==(group=="known")))]
        assert len({a["parent"]for a in v})==len(v)
        draw=rng.integers(0,len(v),size=(16000,len(v)))
        for label in tuple(t[0]):
            if label in ("split","parent"):continue
            x=np.array([float(a[label])*1.e3 for a in v])
            low,high=np.quantile(np.median(x[draw],1),[.025,.975])
            rows.append(dict(part=k,group=group,measure=label,n=len(v),median_mN=np.median(x),q025=low,q975=high,
                  maximum_mN=x.max(),mean_mN=x.mean(),over_tolerance=int((x>1.e-4).sum()),over_10=int((x>10.).sum())))
    export(out/"limits.csv",rows);export(out/"parents.csv",t)
    result(dict(n=len(t),lp=sum(z["lp"]for z in b),maxgap=np.max([z["gap"]for z in b],0).tolist(),units="N"))
def plan():
    jobs={}
    for k,a in names():jobs[k+str(a)]=Task("mx_walimits.py",(k,a),files=F+parts(k))
    jobs["summary"]=Task("mx_walimits.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="summary":close(out)
    else:sweep(op,int(sys.argv[2]),out)
