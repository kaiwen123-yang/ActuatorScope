"""Paired parent evaluation. Test the deployed action, not the head's average risk score."""
from base39 import *
from scipy.stats import t as student
from jobs39 import job,run
import admission_policy39 as actor
from admission_policy39 import CTRL,R,LOCK,SELECT,REVIEW,ROLES,MATRIX,POLICIES,LEVELS,CUT,truth,pr,d
from latent_certificate38 import certificate
from latent_risk_audit38 import numeric

FINAL=CTRL/"check/final.json"
CORE=("qualified_mrad","gain_mrad","bad","harm","changed")
NTEST=len(POLICIES)*len(d.LEVELS)*len(CORE)
RECIPE=[Path(q.__file__)for q in (actor,pr,truth,d,actor.learn)]+[
         CODE/"tools/r38/latent_certificate38.py",CODE/"tools/r38/latent_risk_audit38.py"]
assert NTEST==600


def source():
    return {**actor.source(),**signed(__file__,*RECIPE)}


def effect(trial,idx,cut):
    n=idx.size
    r=np.arange(n)
    cost=trial["cost"][cut]
    command=trial["orders"][cut,r,idx]
    dcost=cost[r,idx]-cost[:,0]
    gain=-dcost[:,0]
    risk=(dcost[:,1:]>1.e-7).any(1)
    anyarm=lambda x:x.reshape(-1,2).any(1)
    mean=lambda x:x.reshape(-1,2).mean(1)
    parent=anyarm(command)
    failed=anyarm(risk&command)
    a=np.stack([mean(np.where(risk,0.,gain)),mean(gain),anyarm(risk),anyarm(gain< -1.e-7),parent],1)
    assert n%2==0 and not np.any(failed&~parent)
    further=dict(issued=int(command.sum()),untriggered=int((risk&~command).sum()),
           affected=int(risk.sum()),outside=int(anyarm((dcost[:,1:]>.01).any(1)).sum()),
           min_arm=gain.min(),lower05=np.sort(a[:,1])[:int(np.ceil(.05*len(a)))].mean())
    return a,failed,parent,dcost[:,1:],further


def event(failed,parent,alpha):
    item=certificate(len(failed),int(parent.sum()),int(failed.sum()),alpha)
    wealth,lower,ok=numeric(failed,parent,alpha)
    np.testing.assert_allclose([item["log_e"],item["lower"]],[wealth,lower],rtol=0.,atol=1.e-10)
    assert int(ok)==int(item["accepted"])
    return item


def tier_stage(k):
    role=d.ROLE[k]
    assert role in ("tune","review")
    a=actor.choices(k)
    result=truth.get(k)
    alpha=.05/(len(POLICIES)*8*2*(len(LEVELS)if role=="tune"else 1))
    rows=[]
    for i,m in enumerate(POLICIES):
        for j,h in enumerate(a["threshold"][i]):
            action=a["actions"][i,j,CUT].astype(int)
            x,bad,touch,raw,misc=effect(result,action,CUT)
            test=event(bad,touch,alpha)
            rows.append(dict(group=k,program=d.K[d.KEY[k]],condition=d.CASE[k],method=m,
                        threshold=h,**test,**dict(zip(CORE,x.mean(0),strict=True)),**misc))
    return rows


def evaluate(stage):
    assert stage in ("tune","review")
    entries=[r for k in MATRIX[stage]for r in tier_stage(k)]
    table_path=R/f"admission_{stage}.csv"
    export(table_path,entries)
    if stage=="tune":
        assert len(entries)==1920
        options={}
        for name in POLICIES:
            stats=[]
            for value in LEVELS:
                cells=[r for r in entries if r["method"]==name and value==r["threshold"]]
                assert len(cells)==8
                q=np.array([r["qualified_mrad"]for r in cells])
                passes=sum(r["accepted"]for r in cells)
                stats.append((int(passes),float(q.min()),float(q.mean()),-value))
            a,b,c,minus=max(stats)
            options[name]=dict(passed=a,meets=a==8,threshold=-minus,minimum=b,mean=c,
                       eligible=sum(s[0]==8 for s in stats))
        write(SELECT,dict(source=source(),models=sha(LOCK),files=sha(table_path),family=3840,
              actions=sha(truth.permit(stage)),outcomes=sha(truth.seal(stage)),methods=options))
        print("selected",options["arrival"],flush=True)
    else:
        assert len(entries)==160
        methods={}
        prior=read(SELECT)["methods"]
        for m in POLICIES:
            cells=[r for r in entries if r["method"]==m]
            assert len(cells)==8 and all(q["threshold"]==prior[m]["threshold"]for q in cells)
            accepted=int(sum(v["accepted"]for v in cells))
            methods[m]=dict(passed=accepted,meets=bool(accepted==8 and prior[m]["meets"]))
        write(REVIEW,dict(source=source(),previous=sha(SELECT),files=sha(table_path),family=320,
                actions=sha(truth.permit(stage)),outcomes=sha(truth.seal(stage)),methods=methods))
        print("reviewed",methods["arrival"],flush=True)


def outputs(group):
    stem=CTRL/"check"/group
    return tuple(stem.with_suffix(x) for x in (".csv",".npz",".json"))


def exam(group):
    assert group in d.HELD
    rows=[]
    values=[]
    burden=[]
    for k in d.SETS[group]:
        x=actor.choices(k)
        y=truth.get(k)
        fixed=pr.read_one(k,"arrival")
        indices=np.concatenate([x["actions"][:,0],fixed["picked"][None]],0)
        modes=(*POLICIES,"signed")
        within=[]
        bills=[]
        for j,phase in enumerate(pr.PHASE):
            group_metrics=[]
            cost=[]
            for i,m in enumerate(modes):
                q=indices[i,j]
                ids=np.arange(len(q))
                ledger,fail,trigger,charges,meta=effect(y,q,j)
                group_metrics.append(ledger)
                cost.append(np.stack([(charges>1.e-7).sum(0),charges.mean(0),
                         charges.clip(min=0.).mean(0),charges.max(0),np.quantile(charges,.99,axis=0)]))
                if m=="signed"or j!=CUT:
                    # Descriptive rows do not enter the risk-test family.
                    fields=dict(parents=512,triggers=int(trigger.sum()),failures=int(fail.sum()),
                        risk=fail.sum()/trigger.sum()if trigger.any()else "",coverage=trigger.mean(),
                        lower="",log_e="",level="",required="",accepted="")
                    threshold=""
                else:
                    fields=event(fail,trigger,.05/1920.)
                    threshold=x["threshold"][i,0]
                rows.append(dict(group=group,program=d.K[group],condition=d.CASE[k],cut=phase,method=m,
                       threshold=threshold,**fields,**dict(zip(CORE,ledger.mean(0),strict=True)),**meta))
            within.append(np.stack(group_metrics))
            bills.append(np.stack(cost))
        values.append(np.stack(within))
        burden.append(np.stack(bills))
    f,g,r=outputs(group)
    export(f,rows)
    data=np.stack(values)
    assert data.shape==(6,3,21,512,5)
    save(g,result=data,burden=np.stack(burden))
    write(r,dict(source=source(),prior=sha(REVIEW),tag=group,report=sha(f),data=sha(g),
          prediction=sha(truth.permit("exam")),outcomes=sha(truth.seal("exam"))))
    print(group,len(rows),flush=True)


def final():
    assert read(REVIEW)["previous"]==sha(SELECT)
    received=[]
    evaluations=[]
    all_charges=[]
    for k in d.HELD:
        f,g,r=outputs(k)
        assert read(r)==dict(source=source(),prior=sha(REVIEW),tag=k,report=sha(f),data=sha(g),
            prediction=sha(truth.permit("exam")),outcomes=sha(truth.seal("exam")))
        received+=table(f)
        arrays=load(g)
        evaluations.append(arrays["result"])
        all_charges.append(arrays["burden"])
    metrics=np.stack(evaluations)
    costs=np.stack(all_charges)
    assert metrics.shape==(8,6,3,21,512,5)and costs.shape==(8,6,3,21,5,12)
    verify=read(REVIEW)["methods"]
    selected=read(SELECT)["methods"]
    main=[]
    aux=[]
    tests=[]
    burden=[]
    summary=[]
    status={}
    for i,name in enumerate((*POLICIES,"signed")):
        if name!="signed":
            allrows=[r for r in received if r["method"]==name and r["cut"]=="reverse"]
            count=sum(int(r["accepted"])for r in allrows)
            assert len(allrows)==48
            status[name]=dict(threshold=selected[name]["threshold"],selected=selected[name]["passed"],
                   review=verify[name]["passed"],exam=count,all_passed=bool(count==48 and verify[name]["meets"]))
        for j,level in enumerate(d.LEVELS):
            for t,phase in enumerate(pr.PHASE):
                subset=[q for q in received if q["condition"]==level and q["method"]==name and q["cut"]==phase]
                assert len(subset)==8
                avg=metrics[:,j,t,i].mean((0,1))
                np.testing.assert_allclose(avg,[np.mean([float(r[k])for r in subset])for k in CORE],atol=1.e-10)
                nt=sum(int(x["triggers"])for x in subset)
                nb=sum(int(x["failures"])for x in subset)
                signed=t==CUT and name!="signed"
                passes=sum(int(x["accepted"])for x in subset)if signed else ""
                summary.append(dict(method=name,condition=level,cut=phase,parents=4096,
                      approved=passes,triggers=nt,failures=nb,risk=nb/nt if nt else "",
                      worst_rate=max([float(x["risk"])for x in subset if x["risk"]!=""]or [0.]),
                      **dict(zip(CORE,avg,strict=True)),worst_arm=min(float(x["min_arm"])for x in subset)))
                if t!=CUT:
                    aux.extend(subset)
                    continue
                main.extend(subset)
                for l,unit in enumerate(truth.sim.COST_NAMES[1:]):
                    x=costs[:,j,t,i,:,l]
                    burden.append(dict(method=name,condition=level,metric=unit,arms=8192,positive=int(x[:,0].sum()),
                         change=x[:,1].mean(),excess=x[:,2].mean(),maximum=x[:,3].max(),mean_group_q99=x[:,4].mean()))
                if i:
                    delta=metrics[:,j,t,0]-metrics[:,j,t,i]
                    mu=delta.mean((0,1))
                    radius=student.isf(.025/NTEST,511)*np.sqrt(delta.var(axis=1,ddof=1).sum(0)/512.)/8.
                    for a,key in enumerate(CORE):
                        tests.append(dict(method=POLICIES[0],other=name,condition=level,measure=key,
                           parents=4096,estimate=mu[a],lower=mu[a]-radius[a],upper=mu[a]+radius[a],family=NTEST))
    assert len(tests)==600 and len(main)==1008 and len(aux)==2016 and len(burden)==1512
    for k,rows in (("main",main),("common",[r for r in aux if r["cut"]=="common"]),
                   ("forward",[r for r in aux if r["cut"]=="forward"]),
                   ("summary",summary),("comparisons",tests),("burden",burden)):
        assert len(rows)==(1008 if k in ("main","common","forward")else len(rows))
        export(R/f"admission_{k}.csv",rows)
    export(R/"admission_status.csv",[dict(method=m,**q)for m,q in status.items()])
    write(FINAL,dict(source=source(),methods=status,authority=sha(REVIEW),outcomes=sha(truth.seal("exam")),
                    records=len(main),comparisons=len(tests),checks=1920,tests=[sha(outputs(k)[-1])for k in d.HELD]))
    print("eligibility",status["arrival"],flush=True)


def graph(stage,dry=False):
    inputs=[]if dry else [truth.permit(stage),truth.seal(stage),LOCK]
    if stage in ("tune","review"):
        yield job("calibrate",["admission_evaluate39.py",stage],[R/f"admission_{stage}.csv",
             SELECT if stage=="tune" else REVIEW],sources=RECIPE,inputs=inputs+([]if dry or stage=="tune"else [SELECT]))
    else:
        for k in d.HELD:
            yield job(k,["admission_evaluate39.py","exam",k],outputs(k),inputs=inputs+([]if dry else [REVIEW]),sources=RECIPE)
        tables=[R/f"admission_{k}.csv"for k in ("main","common","forward","summary","comparisons","burden","status")]
        yield job("summary",["admission_evaluate39.py","final"],[*tables,FINAL],
                  deps=d.HELD,sources=RECIPE,inputs=inputs+([]if dry else [REVIEW]))


def test():
    for phase in ROLES:
        g=dict(graph(phase,True))
        print(phase,len(g),sum(len(r["outputs"])for r in g.values()),flush=True)
    y=truth.get(actor.PILOT)
    rng=np.random.default_rng(392299)
    for j in range(3):
        for constant in (0,1,2,16,-1):
            i=np.full(128,constant)if constant>=0 else rng.integers(0,17,128)
            a,fail,trigger,c,extra=effect(y,i,j)
            stats=event(fail,trigger,.05/1920)
            assert stats["parents"]==64 and (a[:,2]>=fail).all()
            if constant in (0,1):
                assert not trigger.any()and not a.any()
    print("two identical references, limits and random fixture",flush=True)


if __name__=="__main__":
    command=sys.argv[1]
    if command=="queue":
        stage=sys.argv[2]
        run("admissionscore"+stage,graph(stage),dict(cpu=4,gpu=1),check="--check"in sys.argv)
    elif command=="test":
        test()
    elif command=="exam":
        exam(sys.argv[2])
    elif command=="final":
        final()
    else:
        evaluate(command)
