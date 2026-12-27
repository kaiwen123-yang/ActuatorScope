"""Simultaneously review conditional risk and activation on new parent-level policy mixtures."""
from base39 import *
from scipy.stats import t as study
from collections import defaultdict
import early_run39 as stage
import delayed_score39 as validation
from early_run39 import D,PLAN,SELECTION,CHECK,MODES,CHOOSE,REVIEW,TEST,POLICIES,PILOT
from early_data39 import SPEC,KINDS
from early_gate39 import UPPER,SCHEDULE

R=D/"tables"
CORE=("qualified_mrad","gain_mrad","bad","harm","changed")
KEYS=("active","change","choice","paid")
CONDITIONS=("wait",*(f"{m}_{j}" for m in MODES for j in range(len(UPPER))))
assert len(CONDITIONS)==41 and len(POLICIES)==9


def signature():
    return {**stage.source(),**signed(__file__,validation.__file__)}


def route(x,decision):
    return {k:stage.combine(x[k],decision)for k in KEYS}


def check_group(tag,role,alpha):
    x=stage.get(tag)
    indices=stage.selected(tag,role)
    labels=CONDITIONS if role=="all"else POLICIES
    results=[]
    for name,z in zip(labels,indices,strict=True):
        cfg=route(x,z)
        stats=validation.test(cfg,alpha)
        n=len(z[0])//2
        early=(z!=0).reshape(len(z),n,2).any((0,2))
        results.append(dict(tag=tag,case=SPEC[tag][3],method=name,early=int(early.sum()),
                    early_rate=early.mean(),**stats))
    return results


def choose():
    rows=[z for tag in CHOOSE for z in check_group(tag,"all",.05/328.)]
    assert len(rows)==41*4
    out={}
    for m in MODES:
        options=[]
        candidate=None
        for j in (-1,*range(len(UPPER))):
            name="wait"if j<0 else f"{m}_{j}"
            cells=[a for a in rows if a["method"]==name]
            assert len(cells)==4
            yes=all(a["accepted"]for a in cells)
            q=[a["qualified_mrad"]for a in cells]
            key=(min(q),sum(q)/4,-sum(a["early"]for a in cells),-j)
            if yes:
                options.append((key,j))
        if options:
            k,best=max(options)
            candidate=dict(tier=best,meets=True,groups=4,eligible=len(options),floor=k[0],mean=k[1])
        else:
            candidate=dict(tier=-1,meets=False,groups=4,eligible=0)
        out[m]=candidate
    f=R/"early_selection.csv"
    export(f,rows)
    write(SELECTION,dict(selectors=out,proposals=sha(PLAN),source=signature(),table=sha(f),family=328))
    print(out,flush=True)


def verify():
    choices=read(SELECTION)
    assert choices["table"]==sha(R/"early_selection.csv")
    records=[r for tag in REVIEW for r in check_group(tag,"frozen",.05/40.) if r["method"]in MODES]
    assert len(records)==20
    f=R/"early_review.csv"
    export(f,records)
    accepted={m:sum(int(x["accepted"])for x in records if x["method"]==m)for m in MODES}
    decisions={m:bool(accepted[m]==4 and choices["selectors"][m]["meets"])for m in MODES}
    write(CHECK,dict(choice=sha(SELECTION),table=sha(f),source=signature(),groups=accepted,
          approved=decisions,family=40))
    print(accepted,decisions,flush=True)


def intervals(v):
    assert v.shape==(8,1024,5)
    m=v.mean((0,1))
    err=np.sqrt(v.var(1,ddof=1).sum(0)/1024)/8.
    width=err*study.isf(.025/40.,1023)
    return [dict(measure=h,parents=8192,point=m[j],lower=m[j]-width[j],upper=m[j]+width[j],family=40,
                   increased=int((v[...,j]>1.e-10).sum()),decreased=int((v[...,j]<-1.e-10).sum()))
            for j,h in enumerate(CORE)]


def final():
    previous=read(CHECK)
    assert previous["choice"]==sha(SELECTION) and previous["table"]==sha(R/"early_review.csv")
    matrices=defaultdict(list)
    gates=[]
    cells=[]
    charges=[]
    records=[]
    for tag in TEST:
        data=stage.get(tag)
        routing=stage.selected(tag,"frozen")
        for k,index in zip(POLICIES,routing,strict=True):
            a=route(data,index)
            if k in MODES:
                for code,ix in (("trained",slice(2)),("unseen",slice(2,4))):
                    z={q:r[ix]for q,r in a.items()}
                    gates.append(dict(method=k,group=tag,family=SPEC[tag][3],scope=code,**validation.test(z,.05/160.)))
            metrics=validation.quantity(a)
            matrices[k].append(np.column_stack([metrics[u].mean(0)for u in CORE]))
            for j,program in enumerate(KINDS):
                y=metrics["gain_mrad"][j]
                before=np.array(index[j])
                trigger=int(metrics["changed"][j].sum())
                adverse=int(metrics["exposed"][j].sum())
                group=dict(group=tag,method=k,program=program,family=SPEC[tag][3])
                cells.append(dict(**group,parents=len(y),triggers=trigger,adverse=adverse,
                      rate=adverse/trigger if trigger else "",tail05_mrad=np.sort(y)[:52].mean(),
                      min_arm_mrad=metrics["worst"][j].min(),initial_rollout=a["choice"][j,:,0].astype(bool).mean(),
                      **{key:v[j].mean()for key,v in metrics.items()}))
                for z,kind in enumerate(SCHEDULE):
                    use=before==z
                    records.append(dict(**group,routed=kind,arms=int(use.sum()),total=len(use),
                         changed=int(a["active"][j,use].sum()),increased=int((a["change"][j,use,1:]>1.e-7).any(-1).sum()),
                         mean_gain=float(a["change"][j,use,0].mean())if use.any()else ""))
                for ix,name in enumerate(stage.sim.COST_NAMES[1:]):
                    q=a["change"][j,:,ix+1]
                    charges.append(dict(**group,metric=name,arms=len(q),rise=int((q>1.e-7).sum()),
                          mean=q.mean(),positive=q.clip(min=0.).mean(),maximum=q.max(),q99=np.quantile(q,.99)))
        print(tag,flush=True)
    rows=[]
    for k in POLICIES[1:]:
        rows.extend([dict(against=k,**s)for s in intervals(np.stack(matrices["stress"])-np.stack(matrices[k]))])
    assert len(rows)==40 and len(gates)==80
    aggregated=[]
    for m in POLICIES:
        for program in (*KINDS,"all"):
            a=[v for v in cells if v["method"]==m and program in (v["program"],"all")]
            assert len(a)==(32 if program=="all"else 8)
            b=sum(v["adverse"]for v in a)
            n=sum(v["triggers"]for v in a)
            aggregated.append(dict(method=m,program=program,parents=8192,conditions=len(a),triggers=n,adverse=b,
               rate=b/n if n else "",worst_arm=min(v["min_arm_mrad"]for v in a),
               **{key:np.mean([v[key]for v in a])for key in (*CORE,"exposed","large","arm_bad","choices","initial_rollout","tail05_mrad")}))
    decisions={}
    for m in MODES:
        ok=sum(int(v["accepted"])for v in gates if v["method"]==m)
        decisions[m]=dict(passed=ok,all_checks=bool(ok==16 and previous["approved"][m]))
    for k,a in (("cells",cells),("summary",aggregated),("checks",gates),("pairs",rows),("routes",records),("burden",charges)):
        export(R/f"early_{k}.csv",a)
    write(stage.FINAL,dict(policy=sha(SELECTION),review=sha(CHECK),eligible=decisions,source=signature(),
        rows=len(cells),family=160,commits={k:sha(stage.files(k)[1])for k in TEST}))
    print(decisions,flush=True)


def pilot():
    assert len(POLICIES)==9 and len(CONDITIONS)==41
    z=check_group(PILOT,"all",.05/328.)
    assert len(z)==41 and all(k["parents"]==64 for k in z)
    write(R/"early_proof.json",dict(outcome=sha(stage.files(PILOT)[1]),rules=len(z),
         replay=read(stage.files(PILOT)[1])["maximum"],source=signature()))
    print("pilot routes",len(z),flush=True)


if __name__=="__main__":
    {"pilot":pilot,"select":choose,"review":verify,"report":final}[sys.argv[1]]()
