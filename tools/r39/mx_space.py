"""Privileged local feasibility diagnostic. Never used as a policy or evaluation input."""
import sys,os,json,warnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from mx_fork import *
from mx_flow import Task,verify_graph
from mx_counts import MAIN
from collections import Counter

DELTAS=(.004,.002,.001,.0005,.00025,.000125,.0000625)
GAP=2.e-5

def prices(task,a):
    force=task in ("pad","pull")
    return np.r_[a[int(force)],a[6:],a[3] if force else 0.]

def legal_excess(x,ref):
    return np.max(x[1:]-ref[1:])

def directions(deriv):
    # Trust-region direction and joint margins. Coordinates have identical radian units.
    size=np.linalg.norm(deriv,axis=1)
    M=deriv/(size[:,None]+1.e-12)
    known=size[1:]>1.e-6
    A=M[1:][known]
    if not len(A) or size[0]<=1.e-8:return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        ret=linprog(-np.r_[np.zeros(24),1.],np.c_[np.vstack([M[0],A]),np.ones(len(A)+1)],
            np.zeros(len(A)+1),bounds=[(-1,1)]*24+[(0,None)],method="highs",options={"threads":1})
        if not ret.success:raise RuntimeError(ret.message)
        rho=ret.x[-1]
        bank=[]
        for ratio in (1.,.35,.05,0.):
            if ratio==1.:vec=ret.x[:-1]
            else:
                r=linprog(M[0],A,np.full(len(A),-ratio*rho),bounds=[(-1,1)]*24,
                          method="highs",options={"threads":1})
                if not r.success:continue
                vec=r.x
            if np.max(abs(vec))>.0001 and not any(np.allclose(vec,a[0]) for a in bank):
                bank.append((vec,rho,ratio))
        return bank

def opportunity(i,ix,folder,repeat=False):
    task,phase,side=ALL[ix]
    cut=SCHEDULE[task][phase]
    tr=scenario(3992101,i,task,side)
    root=verify(DIR/"cross"/f"p{i//8*8}",False)
    d=i%8
    with np.load(root/"legal.npz")as f:legal={k:v[d].astype(float)for k,v in f.items()}
    with np.load(root/"plant.npz")as f:state=f["x"][d,ix],f["queue"][d,ix]
    model=tr.arm(2)
    base=legal['base'][ix].copy()
    def run(change,obj=model):
        legal["base"][ix]=base+change.reshape(4,6)
        r=run_arm(tr,obj,cut,state,legal,ix,1,0,obj.sub)
        return prices(task,r["all"]),r["all"]
    begin,_=run(np.zeros(24))
    with np.load(verify(DIR/"cross"/f"t{i//8*8}",False)/"actual.npz")as f:
        prev=f["all"][d,ix,1]
        for key in (0,):np.testing.assert_allclose(begin,prices(task,prev[key]),atol=3.e-5,rtol=5.e-5)
    old=np.array([prices(task,r) for r in prev])
    orig=max((old[0,0]-v[0] for v in old if legal_excess(v,old[0])<=1.e-7),default=0.)
    deriv=np.array([(run(x)[0]-run(-x)[0])/(2*GAP)for x in np.eye(24)*GAP]).T
    dirs=directions(deriv)
    best=begin;bestact=np.zeros(24);rho=0.;accepted=0;worlds=[begin]
    for vec,margin,ratio in dirs:
        rho=margin
        for scaling in DELTAS:
            choice=vec*scaling
            r,_=run(choice)
            worlds.append(r)
            if legal_excess(r,begin)<=1.e-7 and r[0]<begin[0]-1.e-7:
                accepted+=1
                if r[0]<best[0]:best=r;bestact=choice.copy()
    # Same snapshot, doubled integration density, never reselect.
    refined=tr.arm(4)
    b0,_=run(np.zeros(24),refined)
    z,_=run(bestact,refined)
    ok=legal_excess(z,b0)<=1.e-7 and z[0]<b0[0]-1.e-7
    fine_gain=b0[0]-z[0] if ok else 0.
    return dict(parent=i,task=task,phase=phase,side=side,old=orig,scale=rho,
            base=begin[0],gain=begin[0]-best[0],action_abs_rad=max(abs(bestact)),trials=len(worlds)+50,
            accepted=accepted,half_gain=fine_gain,half_excess=legal_excess(z,b0),
            fixed_point=bool(max(abs(bestact))>0 and not ok)),dict(grad=deriv,baseline=begin,action=bestact,best=best)

def run_parent(i,out):
    rows=[];data=[]
    for k in range(len(ALL)):
        r,z=opportunity(i,k,out);rows.append(r);data.append(z)
    save(out/"directions.npz",**{k:np.stack([x[k] for x in data]) for k in data[0]})
    result(dict(rows=rows))
    print(i,len(rows),[round(np.mean([v['half_gain'] for v in rows if v["task"]==t]),6)for t in TASKS],flush=True)

def plan():
    verify_graph("cross",True)
    files=tuple(source_files())+tuple(f"mx_{n}.py" for n in ("tasks","roll","policy","linear","fork","counts"))+(
        DIR/"cross/manifest.json",DIR/"cross/summary/done.json")
    jobs={f"parent_{i}":Task("mx_space.py",(i,),files=files)for i in range(64)}
    jobs["summary"]=Task("mx_space.py",("score",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]!="score":run_parent(int(sys.argv[1]),out)
    else:
        rows=[v for k in json.loads(os.environ["MX_DEPS"])for v in json.loads((dep(k)/"result.json").read_text())["rows"]]
        assert len(rows)==1024
        export(out/"detail.csv",rows)
        stats=[]
        for t,phase in it.product(TASKS,range(2)):
            q=[v for v in rows if v["task"]==t and v["phase"]==phase]
            col=lambda f:np.array([v[f] for v in q])
            stats.append(dict(task=t,phase=phase,n=len(q),parents=len(set(col("parent"))),
                    old=int((col("old")>1.e-7).sum()),margin=int((col("scale")>1.e-7).sum()),
                    gain=int((col("gain")>1.e-7).sum()),replicated=int((col("half_gain")>1.e-7).sum()),
                    initial=col("base").mean(),old_mean=col("old").mean(),mean=col("gain").mean(),
                    reproduced=col("half_gain").mean(),failed=int(col("fixed_point").sum())))
        export(out/"space.csv",stats)
        result(dict(calls=sum(v["trials"] for v in rows),samples=len(rows)))
