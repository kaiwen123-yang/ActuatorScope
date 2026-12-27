"""Paired risk calibration and held-out control evaluation. Disjoint group IDs are enforced."""
from base39 import *
from scipy.stats import t as student
import loop39 as policy
from loop39 import C, data, LINE, core, NATIVE, METRICS, CONDITIONS, LEARNED, get, sim
from latent_certificate38 import certificate
from latent_risk_audit38 import numeric
from collections import defaultdict

CHOICE=C/"selected.json"
REVIEW=C/"review.json"
OUTPUT=C/"report"
OUTPUT.mkdir(exist_ok=True)
SUMMARY=("control_cells","control_means","control_pairs","control_burden","control_requests","control_stress")


def flags(item,index=-1):
    # Input axes: program, physical history row, decision cut, metric.
    gain=item["change"][:,:,index,0]
    bad=(item["change"][:,:,index,1:]>sim.EPS).any(-1)
    changed=item["active"][:,:,index]
    return gain,bad,changed


def certify(item,alpha):
    gain,bad,changed=flags(item)
    hit=lambda x:x.reshape(len(x),-1,2).any(axis=(0,2))
    trigger=hit(changed)
    adverse=hit(changed&bad)
    cert=certificate(len(trigger),int(trigger.sum()),int(adverse.sum()),alpha)
    wealth,lower,ok=numeric(adverse,trigger,alpha)
    np.testing.assert_allclose([wealth,lower],[cert["log_e"],cert["lower"]],atol=1.e-10,rtol=0.)
    assert ok==cert["accepted"]
    return dict(**cert,qualified_mrad=np.where(bad,0.,gain).mean(),gain_mrad=gain.mean(),
                harm=int(hit(gain< -sim.EPS).sum()),any_bad=int(hit(bad).sum()))


def select():
    rows,rank=[],[]
    for j,r in enumerate(LEARNED):
        group=[]
        for k in data.CAL[:4]:
            a=get("select","joint",r,k)
            out=certify(a,.05/80.)
            rows.append(dict(method="joint",rule=r,group=k,**out))
            group.append(out)
        keep=all(v["accepted"]for v in group)
        q=[v["qualified_mrad"]for v in group]
        rank.append((int(keep),float(min(q)),float(np.mean(q)),-j,r))
    accepted,worst,mean,_,rule=max(rank)
    fp=C/"selection.csv"
    export(fp,rows)
    assert len(rows)==40
    write(CHOICE,dict(cal=sha(fp),rule=rule,meets=accepted,lowest=worst,mean=mean,n=2048,
        groups=data.CAL[:4],levels=LEARNED,trained=sha(core.MODELS/"locked.json"),source=signed(__file__)))
    print(accepted,rule,worst,mean)


def review():
    selected=read(CHOICE)
    assert selected["cal"]==sha(C/"selection.csv")
    rule=selected["rule"]
    rows=[dict(method="joint",rule=rule,group=k,**certify(get("review","joint",rule,k),.05/8.))
          for k in data.CAL[4:]]
    export(C/"review.csv",rows)
    passed=int(all(x["accepted"]for x in rows))
    write(REVIEW,dict(choice=sha(CHOICE),rule=rule,check=sha(C/"review.csv"),meets=passed,
                      both=int(passed and selected["meets"]),n=2048,source=signed(__file__)))
    print(rows,flush=True)


def controls(gain,bad,active):
    n=len(gain)
    mean=lambda x:x.reshape(n,-1,2).mean(-1)
    anyarm=lambda x:x.reshape(n,-1,2).any(-1)
    return dict(qualified_mrad=mean(np.where(bad,0.,gain)),gain_mrad=mean(gain),bad=anyarm(bad),
              harm=anyarm(gain< -sim.EPS),changed=anyarm(active),exposed_bad=anyarm(bad&active))


def files(tag):
    return [C/(tag+"_"+name+".csv")for name in ("cells","burden","requests")]+[C/(tag+"_paired.npz")]


def summarize(tag):
    assert tag in data.LOOP
    cells,items,requests=[],[],[]
    baselines=None
    matrix={}
    for m,policy_name in CONDITIONS:
        data0=get("control",m,policy_name,tag)
        if baselines is None:
            baselines=data0["base"]
        else:
            np.testing.assert_array_equal(data0["base"],baselines)
        plans=data0["plans"]
        before=np.concatenate([np.zeros_like(plans[:,:,:1]),plans[:,:,:-1]],2)
        for j,tick in enumerate(policy.CLOCK):
            np.testing.assert_array_equal(plans[:,:,j,:tick+1],before[:,:,j,:tick+1])
        for stage,ix in (("once",0),("loop",3)):
            gain,bad,active=flags(data0,ix)
            vector=controls(gain,bad,active)
            key=f"{m}.{policy_name}.{stage}"
            matrix[key]=np.stack([vector[k]for k in (*METRICS,"exposed_bad")],-1)
            for j,kind in enumerate(data.KINDS):
                d=data0["change"][j,:,ix]
                a=policy.codes("control",policy_name)
                touched=int(vector["changed"][j].sum())
                hit=int(vector["exposed_bad"][j].sum())
                group=dict(group=tag,case=data.FAMILIES[data.LOOP.index(tag)%4],program=kind,model=m,policy=policy_name)
                n=len(d)//2
                assert n==512
                net=vector["gain_mrad"][j]
                increase=(d[:,1:]>.01).any(-1)
                cells.append(dict(**group,stage=stage,actual_rule=a,parents=n,base_mrad=baselines[j,:,0].mean(),
                    **{k:vector[k][j].mean() for k in METRICS},triggers=touched,events=hit,
                    conditional=hit/touched if touched else "",bad_or_harm=(vector["bad"][j]|vector["harm"][j]).mean(),
                    arm_bad=bad[j].mean(),any_large=increase.reshape(n,2).any(1).mean(),
                    worst_mrad=net.min(),tail05_mrad=np.sort(net)[:26].mean(),bad_gain=np.where(bad[j],gain[j],0.).mean()))
                if stage!="loop":
                    continue
                for k,name in enumerate(sim.COST_NAMES[1:],1):
                    delta=d[:,k]
                    items.append(dict(**group,metric=name,mean=delta.mean(),positive_mean=delta.clip(min=0.).mean(),
                         p99=np.quantile(delta,.99),maximum=delta.max(),parents=n,
                         affected=int((delta>sim.EPS).reshape(n,2).any(1).sum()),
                         large=int((delta>.01).reshape(n,2).any(1).sum())))
                shifts=data0["change"][j]
                marginal=np.diff(shifts,axis=1,prepend=np.zeros_like(shifts[:,:1]))
                for k,tick in enumerate(policy.CLOCK):
                    changed=data0["first"][j,:,k]
                    valid=changed>=0
                    selected=data0["choice"][j,:,k]>0
                    assert np.all(~valid|selected)
                    requests.append(dict(**group,tick=tick,rows=len(d),choices=int(selected.sum()),changed=int(valid.sum()),
                       withdrawn=int((selected&~valid).sum()),mean_first_ms=float(20.*(changed[valid]-tick).mean())if valid.any()else "",
                       change_mrad=marginal[:,k,0].mean(),bad_step=int((marginal[:,k,1:]>sim.EPS).any(-1).sum()),
                       risk_of_selected=float(data0["risk"][j,selected,k].mean()) if selected.any()else ""))
    out=files(tag)
    for p,rows in zip(out[:3],(cells,items,requests),strict=True):
        export(p,rows)
    assert (len(cells),len(items),len(requests))==(640,3840,1280)
    save(out[-1],**matrix)
    print(tag,len(cells),len(matrix))


def contrasts():
    # First isolate a B substitution; then keep B fixed and replace C.
    groups=dict(model=[],rule=[])
    for r in ("common","sample","native","guard","selected","strict15"):
        for m,code in CONDITIONS:
            if r==code and m!="joint":
                groups["model"].append((("joint",r),(m,r)))
    for m in core.METHODS:
        for r in ("common","sample","native","guard","strict15"):
            groups["rule"].append(((m,"selected"),(m,r)))
    return groups


def final_outputs():
    return [OUTPUT/(name+".csv") for name in SUMMARY]+[OUTPUT/"loop_check.json"]


def pair(x,y,level):
    # Each row of x/y is a stratum (root), each column a distinct parent.
    d=np.asarray(x,dtype=float)-np.asarray(y,dtype=float)
    assert d.ndim==2 and d.shape[1]==512
    mean=d.mean()
    se=np.sqrt(d.var(1,ddof=1).sum()/512)/len(d)
    k=student.ppf(1.-.025/level,511)*se
    return dict(n=d.size,left=x.mean(),right=y.mean(),difference=mean,se=se,low=mean-k,high=mean+k,family=level)


def report():
    def merge(ix):
        return [row for tag in data.LOOP for row in table(files(tag)[ix])]
    actual,burdens,requests=(merge(i)for i in range(3))
    records=[load(files(tag)[3])for tag in data.LOOP]
    keys=list(records[0])
    cube={k:np.stack([r[k]for r in records])for k in keys}
    assert all(a.shape==(8,4,512,6)for a in cube.values())
    averages=[]
    for k,a in cube.items():
        m,r,stage=k.split(".")
        values=a.mean((0,1,2))
        cnt=int(a[...,4].sum())
        err=int(a[...,5].sum())
        means=a.mean(1)[...,1].ravel()
        extra=[row for row in actual if row["model"]==m and row["policy"]==r and row["stage"]==stage]
        assert len(extra)==32
        for j,field in enumerate(METRICS):
            np.testing.assert_allclose(values[j],np.mean([float(row[field])for row in extra]),atol=1.e-11,rtol=0.)
        averages.append(dict(model=m,policy=r,stage=stage,actual_rule=extra[0]["actual_rule"],parents=4096,
          **dict(zip(METRICS,values[:5])),active_cells=cnt,violations=err,conditional=err/cnt if cnt else "",
          mean_any_large=np.mean([float(a["any_large"])for a in extra]),
          worst_condition_risk=max((float(a["conditional"]) for a in extra if a["conditional"]!=""),default=""),
          worst_parent_mrad=means.min(),lower05_mrad=np.sort(means)[:205].mean()))
    paired,stress=[],[]
    family=contrasts()
    for label,comparisons in family.items():
        for (m,r),(other,q)in comparisons:
            for stage in ("loop","once"):
                left,right=[cube[f"{a}.{b}.{stage}"] for a,b in ((m,r),(other,q))]
                for j,name in enumerate(METRICS):
                    info=dict(scope=label,stage=stage,model=m,policy=r,other=other,alternative=q,quantity=name)
                    paired.append(dict(**info,**pair(left[...,j].mean(1),right[...,j].mean(1),len(comparisons)*10)))
                    if stage=="loop":
                        for i,case in enumerate(data.FAMILIES):
                            for t,kind in enumerate(data.KINDS):
                                stress.append(dict(**info,distribution=case,program=kind,**pair(
                                    left[i::4,t,:,j],right[i::4,t,:,j],len(comparisons)*5*16)))
    tables=(actual,averages,paired,burdens,requests,stress)
    for f,rows in zip(final_outputs()[:-1],tables,strict=True):
        export(f,rows)
    write(final_outputs()[-1],dict(version=signed(__file__),selection=read(CHOICE),review=read(REVIEW),
        cells=len(CONDITIONS),parents=4096,rows=[len(r)for r in tables],
        rules=len(family["rule"]),models=len(family["model"]),hashes={f.name:sha(f)for f in final_outputs()[:-1]}))
    print("tables",list(map(len,tables)))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="summarize":
        summarize(sys.argv[2])
    else:
        dict(select=select,review=review,report=report)[mode]()
