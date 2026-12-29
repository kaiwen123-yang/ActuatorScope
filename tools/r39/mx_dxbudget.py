"""Correct the slow branch or allocate within provisional joint budgets. Verify actual trajectories separately."""
from dx_budget import *
import json
GB_SEED=4019381
GB_N=96
GB_BLOCK=2
GB_PAIRS=(("unrestricted","base"),("point","point_clip"),("cumulative","point"),
          ("cumulative_late","late"),("cumulative_cap","force_cap"),
          *((k,b)for k in ("slow05","late","positive","deadband","fixed","confidence","force_cap",
              "point","cumulative","cumulative_late","cumulative_cap")for b in ("base","unrestricted")))

def check_timelines(out):
    models=read_models(verify(DIR/"dxphasecal/weights"))
    values=[];checks=[]
    for i in (0,4,7,10):
        tr,z,j=phase_trial(GB_SEED-1,i,False)
        condition=("steady","servo","meter","feedback_sensor")[(0,4,7,10).index(i)]
        change=phase_condition(tr,GB_SEED-1,i,condition)
        for method,reference in (("base","local"),("unrestricted","mixed")):
            a,q,d=run_budget(tr,z,j,change,method,models,2,True)
            b,r=operate_phase(tr,z,j,change,reference,BASE_GAINS,models,2,True,True)
            values.append(abs(d[-1]-r[-1]).max())
            checks.append(abs(a[:12]-b[:12]).max())
        plant.robot.cache_clear()
    assert max(values)<1.e-9 and max(checks)<1.e-7,(max(values),max(checks))
    result(dict(n=len(values),commands=float(max(values)),metrics=float(max(checks))))

def execute_budget(i0,out):
    net=read_models(verify(DIR/"dxphasecal/weights"))
    records=[];diag=[]
    for i in range(i0,i0+GB_BLOCK):
        tr,z,j=phase_trial(GB_SEED,i,False)
        for cond in GATE_CASES:
            c=phase_condition(tr,GB_SEED,i,cond)
            for sub in (2,4):
                d=[run_budget(tr,z,j,c,k,net,sub)for k in GATE_NAMES]
                values,extra=zip(*d);records.append(values);diag.append(extra)
            print(i,cond,flush=True)
        plant.robot.cache_clear()
    dims=(GB_BLOCK,len(GATE_CASES),2,len(GATE_NAMES))
    r=np.asarray(records).reshape(*dims,40);t=np.asarray(diag).reshape(*dims,6)
    assert np.isfinite(r).all()and np.isfinite(t).all()
    save(out/"scores.npz",actual=r,diagnostic=t)
    result(dict(first=i0,n=GB_BLOCK,runs=int(np.prod(dims))))

def parts_b(q):
    for j,k in enumerate(GATE_CASES):yield k,q[:,j:j+1]
    yield "all",q
    yield "electrical",q[:,2:4]
    idx=np.arange(len(q))
    yield "spatial",q[(idx//4)%3==2]
    yield "new_drive",q[idx%4>=2]

def summarize_budget(out):
    q=[dict(np.load(dep(f"p{i}")/"scores.npz"))for i in range(0,GB_N,GB_BLOCK)]
    y=np.concatenate([v["actual"]for v in q]);h=np.concatenate([v["diagnostic"]for v in q])
    rows=[];contrasts=[];tests=[]
    for (g,data),(_,extra)in zip(parts_b(y),parts_b(h)):
        baseline=data[:,:,:,0]
        for j,k in enumerate(GATE_NAMES):
            u=data[:,:,:,j]
            delta=u-baseline
            flags=joint_contact(u,baseline)
            cnt={s:int(t.any(2).sum())if s in ("burden","over5")else int(t.all(2).sum())for s,t in flags.items()}
            improved=(delta[...,:2]<-DRY).all((2,3))
            risk=(delta[...,4]<=DRY).all(2)
            stats=extra[:,:,:,j]
            rows.append(dict(group=g,method=k,n=len(data),conditions=improved.size,**cnt,
                     force_and_peak=int((improved&risk).sum()),peak_greater=int((~risk).sum()),
                     joint5=int((flags["task"]&~flags["over5"]).all(2).sum()),
                     enabled=int((u[...,12]>0.).any(2).sum()),**dict(zip(NAMES_C,u.mean((0,1,2))[:16])),
                     cost=preference(u).mean(),max_force=u[...,4].max(),max_I=delta[...,28:34].max(),
                     max_shaft=delta[...,34:40].max(),min_budget=stats[...,4].min(),max_provisional=stats[...,5].max()))
        if g not in ("all","steady","electrical","servo","varying","feedback_sensor"):continue
        for a,b in GB_PAIRS:
            x,z=(data[:,:,:,GATE_NAMES.index(name)]for name in (a,b))
            for i in (0,1,3,4,-1):
                s=(x-z)[...,i]if i>=0 else preference(x)-preference(z)
                tests.append((dict(group=g,method=a,reference=b,metric=NAMES_C[i]if i>=0 else "cost"),s.mean((1,2))))
    for entry,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        contrasts.append(dict(**entry,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0))))
    export(out/"closed.csv",rows);export(out/"pairs.csv",contrasts)
    result(dict(seed=GB_SEED,n=GB_N,scenes=GATE_CASES,parameters=BASE_GAINS,versions=GATE_NAMES,
                trials=int(np.prod(y.shape[:-1])),tests=len(contrasts),
                checks=json.loads((dep("parity")/"result.json").read_text())))

def plan():
    for k in ("dxphasecal","dxphasetest"):verify_graph(k,True)
    jobs={"parity":Task("mx_dxbudget.py",("parity",),files=BUDGET_FILES)}
    for i in range(0,GB_N,GB_BLOCK):
        jobs[f"p{i}"]=Task("mx_dxbudget.py",(i,),("parity",))
    jobs["summary"]=Task("mx_dxbudget.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="parity":check_timelines(out)
    elif k=="summary":summarize_budget(out)
    else:execute_budget(int(k),out)
