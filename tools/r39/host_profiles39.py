"""Wall time on one history at a time. Sensor calibration is loaded and measured outside the request."""
from base39 import *
import host_policies39 as host
import arrival_data39 as d
import admission_policy39 as policy
import early_data39 as early
from host_policies39 import stress,router,timing,decision
from controller_check39 import clock
from jobs39 import job,run

ROOT=host.host.ROOT/"records"
R=host.host.R
LOCK=R/"policy_profiles.json"
KEYS=("local","stress")
STATIC=[Path(z.__file__) for z in (host,d,policy,early,stress,router,timing,decision,host.host)]
CHECK=R/"policy_pre.json"


def source():
    return {**host.source(),**signed(__file__,*STATIC,SRC/"controller_check39.py")}


def k_scores(m,n):
    records=[]
    models={s:host.LearnedPolicy(m,s)for s in SEEDS}
    position=policy.POLICIES.index(m)
    for k in d.HELD:
        a=d.get(d.SETS[k][0])
        cal=d.fit37.calibration(a["cmd"][::2,0,:48],a["packet"][::2,0,:48])
        fit={"fit_"+key:np.repeat(z,2,0)for key,z in cal.items()if key in ("param","score","normalized","residual")}
        assignments=d.u.assign(k)
        for tag in d.SETS[k]:
            v=d.get(tag)
            np.testing.assert_array_equal(a["packet"][:,0,:48],v["packet"][:,0,:48])
            frozen=policy.choices(tag)
            ref=frozen["actions"][position,0,2]
            out=frozen["scores"][position,2]
            body=policy.pr.read_one(tag,m)
            actual=policy.truth.get(tag)
            for i in range(2*n):
                fit0={key:q[i:i+1]for key,q in fit.items()}
                net=models[assignments[i]]
                u=v["cmd"][i,1]
                y=v["packet"][i,1]
                net.observe(u[:164],y[:164],fit0)
                time0=clock()
                x=net.plan(u[164:],y[164:],v["ref"][i])
                spent=clock()-time0
                c=x["choice"]
                alpha=ref[i]
                chosen=body["motion"][2,i,c].astype("d")
                expected=(chosen*body["weights"][2,i,:,None,None]).sum(0)
                p=actual["cost"][2,i]
                def grade(ix):
                    q=p[ix]-p[0]
                    return 0. if (q[1:]>1.e-7).any()else -q[0]
                records.append(dict(method=m,case=d.CASE[tag],group=k,program=d.K[k],parent=i//2,arm=i%2,seed=assignments[i],
                    ms=spent,late=int(spent>20.),choice=c,batch=alpha,
                    altered=int(c!=alpha),signed=x["signed"],batch_signed=body["picked"][2,i],
                    raw_changed=int(x["signed"]!=body["picked"][2,i]),
                    sensor_tau_Nm=abs(x["shaft"]-expected[:,1]).max(),angle_rad=abs(x["angle"]-expected[:,0]).max(),
                    score_delta=abs(x["score"][:,0]-out[i,:,1]).max(),risk_delta=abs(x["score"][:,1]-out[i,:,2]).max(),
                    external_gap=abs(x["external"]-body["external"][2,i]),
                    grade=grade(c),reference=grade(alpha),late_proxy=grade(c)if spent<=20. else 0.))
            if n==1:
                return records
        print(k,m,len(records),flush=True)
    return records


def q_scores(n):
    records=[]
    rng=np.random.default_rng(393100)
    models={(m,s):host.FirstPolicy(s,m)for s in SEEDS for m in KEYS}
    for k in early.TEST:
        x=early.get(k)
        state=stress.get(k)
        ref=timing.selected(k,"frozen")
        score=router.get(k)
        assigned=early.u.assign(k)
        for j,kind in enumerate(early.KINDS):
            for i in range(2*n):
                fit={key:q[j,i:i+1]for key,q in x.items()if key.startswith("fit_")}
                u,y,g=x["cmd"][j,i],x["packet"][j,i],x["ref"][j,i]
                for m in rng.permutation(KEYS):
                    policy0=models[m,assigned[i]]
                    policy0.observe(u[:156],y[:156],fit)
                    time0=clock()
                    predicted=policy0.plan(u[156:],y[156:],g)
                    spent=clock()-time0
                    h=router.MODES.index(m)
                    original=ref[h,j,i]
                    current=predicted["selected"]
                    fields=state["picks"][j,i]
                    desired=0 if original==0 else fields[original-1]
                    records.append(dict(method=m,case=early.SPEC[k][3],group=k,program=kind,parent=i//2,arm=i%2,
                           seed=assigned[i],ms=spent,late=int(spent>20.),program_id=current,batch_id=original,
                           altered=int(current!=original),choice=predicted["choice"],batch_choice=desired,
                           raw_changed=int(predicted["choice"]!=desired),
                           picks_changed=int((fields!=predicted["picks"]).any()),
                           local_gap=abs(predicted["visible"][0]-state["basic"][j,i]).max(),
                           scenario_gap=abs(predicted["pressure"][0]-state["stress"][j,i]).max()if m=="stress"else 0.,
                           score_gap=abs(max(predicted["scores"])-score["scores"][h,j,i]),
                           no_change_check=predicted["pressure_difference"]))
                if n==1:
                    return records
        print(k,len(records),flush=True)
    return records


def report():
    q=q_scores(8)
    k=k_scores("arrival",8)
    assert len(q)==1024 and len(k)==768
    for label,group in (("q",q),("k",k)):
        export(R/f"policy_{label}.csv",group)
    summary=[]
    for m in (*KEYS,"arrival"):
        rows=[v for v in (k if m=="arrival"else q)if v["method"]==m]
        for term in list(dict.fromkeys(["all"]+[v["case"]for v in rows])):
            v=[r for r in rows if term in ("all",r["case"])]
            a=np.array([x["ms"]for x in v])
            summary.append(dict(mode=m,condition=term,requests=len(a),median=np.median(a),
                 p95=np.quantile(a,.95),p99=np.quantile(a,.99),max_time=a.max(),late=int((a>20.).sum()),
                 choice=sum(x["altered"]for x in v),primary_changed=sum(x["raw_changed"]for x in v),
                 pressure_max=max(float(x.get("no_change_check",0.))for x in v)))
    export(R/"policy_summary.csv",summary)
    diag={key:float(np.max([row[key]for row in k]))for key in
             ("sensor_tau_Nm","angle_rad","external_gap","score_delta","risk_delta")}
    write(LOCK,dict(source=source(),control=sha(policy.REVIEW),timing=sha(timing.SELECTION),
              reports=summary,score=diag,means={key:np.mean([x[key]for x in k])for key in ("grade","reference","late_proxy")}))
    print([q for q in summary if q["condition"]=="all"],flush=True)


def pilot():
    q=q_scores(1)
    k=k_scores("arrival",1)
    assert len(q)==len(k)==2 and sum(v["altered"]for v in q+k)==0
    write(CHECK,dict(source=source(),q=len(q),k=len(k)))
    print(len(q),len(k),flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="run":
        report()
    else:
        assert read(CHECK)["source"]==source()
        jobs=[job("time",["host_profiles39.py","run"],[LOCK,*[R/f"policy_{name}.csv"for name in
           ("q","k","summary")]],inputs=[CHECK,policy.REVIEW,timing.SELECTION,decision.LOCK],
            sources=[*STATIC,SRC/"controller_check39.py"])]
        run("hostprofiles",jobs,dict(cpu=1,gpu=1),check="--check"in sys.argv)
