"""Readout comparison with all B states frozen, including errors of accept/reject decisions."""
from dx_crossfit import *
from dx_duoscore import metric_loss,rfinal,partitions
CF_S=C_FIT_FILES+("mx_dxcfit.py","mx_dxduoscore.py","dx_duoscore.py",DIR/"dxcfit/summary/done.json")
C_OUTPUTS=("utility_N","effect_N","effect_A","interaction_N","interaction_cost","regret","selected_loss",
           "change","benefit","harm","high5","guard_loss","accepted","false_accept","missed","opportunity")
EVAL_GROUPS=("all","nonbase","servo","electrical","missing","mixture","varying","simultaneous")
EVAL_KEYS=("utility_N","interaction_N","interaction_cost","regret","guard_loss","false_accept")

def issue_scores(kind,out):
    setup(41200)
    x,_=c_inputs("test",kind,"features")
    direct=x["direct"][None]
    fields=dict(direct=direct);parity=[]
    for m in C_LEVEL[1:]:
        values=[]
        for seed in C_SEEDS:
            w=c_weights(kind,m,seed)
            net=as_head(w)
            with torch.no_grad():
                a=net(torch.as_tensor(x["x"])).reshape(*x["x"].shape[:-1],2,17).numpy()*C_SIG
            for h in x["x"][:3].reshape(-1,C_WIDTH):
                z=h
                for layer in ("0","2","4"):
                    z=w[layer+".weight"]@z+w[layer+".bias"]
                    if layer!="4":z=swish(z)
                with torch.no_grad():r=net(torch.as_tensor(h)).numpy()
                parity.append(float(abs((r-z).reshape(2,17)*C_SIG).max()))
            values.append(a.astype("f"))
        fields[m]=np.stack(values)
    assert max(parity)<2.e-5
    assert all(np.isfinite(q).all()for q in fields.values())
    save(out/"contrast.npz",**fields)
    result(dict(name=kind,n=len(x["x"]),parity=max(parity)))

def score_choice(delta,real):
    true=real["effect"].astype(float)
    error=delta.astype(float)-true
    across=error-error[:,:1]
    scores=[rfinal(u)for u in (error[...,0],error[...,1],error[...,5:11],across[...,1],across[...,0])]
    value=metric_loss(real["response"][...,1:,:].astype(float),real["target"])
    limit=lambda d:(d[...,5:]<=1.e-7).all(-1)&(d[...,3]<=1.e-7)
    truth_ok=limit(true)
    forecast_ok=limit(delta)
    def pick(cost):
        return np.concatenate((np.zeros_like(cost[...,:1]),cost),-1).argmin(-1)
    def actual(values,idx):
        return np.take_along_axis(values,idx[...,None],-1)[...,0]
    choice=pick(delta[...,0])
    guarded=pick(np.where(forecast_ok,delta[...,0],np.inf))
    cost=actual(value,choice)
    diff=cost-value[...,0]
    load=real["response"][...,1:,4:]
    high=(load>1.05*load[...,:1,:]+1.e-7).any(-1)
    feasible=np.concatenate((np.ones_like(truth_ok[...,:1]),truth_ok),-1)
    benefit=truth_ok&(true[...,0]<-1.e-5)
    guard_cost=actual(value,guarded)
    false_accept=~actual(feasible,guarded)
    miss=benefit.any(-1)&(guarded==0)
    metrics=(cost-value.min(-1),cost,choice!=0,diff<-1.e-5,diff>1.e-5,actual(high,choice),
             guard_cost,guarded!=0,false_accept,miss,benefit.any(-1))
    scores.extend(q.mean(-1)for q in metrics)
    return np.stack(scores,axis=-1)

def aggregate(out):
    report=[];outcomes={};checks=[];raw=[]
    for kind in FROZEN_B:
        _,t=c_inputs("test",kind,"labels")
        checks.append(json.loads((dep(kind)/"result.json").read_text())["parity"])
        with np.load(dep(kind)/"contrast.npz")as f:
            for m in C_LEVEL:
                metrics=np.stack([score_choice(q,t)for q in f[m]])
                outcomes[kind,m]=metrics.mean(0)
                for j,v in enumerate(metrics):
                    raw.append(dict(world=kind,head=m,seed=0 if m=="direct"else C_SEEDS[j],n=len(v),
                                **dict(zip(C_OUTPUTS,v.mean((0,1))))))
                for group,v in partitions(metrics.mean(0)):
                    report.append(dict(world=kind,head=m,group=group,n=len(v),**dict(zip(C_OUTPUTS,v.mean(0)))))
    tests=[];rows=[]
    compare=[((k,a),(k,b))for k in FROZEN_B for a,b in (("paired","direct"),("delta","direct"),("paired","delta"))]
    compare+= [((k,m),("physical",m))for k in FROZEN_B[1:]for m in C_LEVEL]
    for ma,mb in compare:
        for group,v in partitions(outcomes[ma]-outcomes[mb]):
            if group not in EVAL_GROUPS:continue
            for key in EVAL_KEYS:
                if key.startswith("interaction")and group=="all":continue
                tests.append((dict(world=ma[0],head=ma[1],reference=mb[0],refhead=mb[1],group=group,metric=key),
                              v[:,C_OUTPUTS.index(key)]))
    for meta,d in tests:
        a=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        rows.append(dict(**meta,n=len(d),diff=d.mean(),lo=d.mean()-a,hi=d.mean()+a,lower=int(sum(d<0))))
    export(out/"results.csv",report);export(out/"paired.csv",rows);export(out/"seeds.csv",raw)
    result(dict(seed=C_FOLDS["test"][0],parents=C_FOLDS["test"][1],worlds=FROZEN_B,variants=C_LEVEL,
           comparisons=len(tests),maximum_error=max(checks)))

def plan():
    verify_graph("dxcfit",True)
    jobs={k:Task("mx_dxcscore.py",(k,),files=CF_S)for k in FROZEN_B}
    jobs["summary"]=Task("mx_dxcscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":aggregate(out)
    else:issue_scores(op,out)
