"""Preserve the same policy-level activation and event tests for a new, finite strategy family."""
from base39 import *
from scipy.stats import t as student
from collections import defaultdict
import delayed_run39 as actor
from delayed_run39 import D,CAL,TEST,KINDS,SPEC,CHOOSE,REVIEW,CANDIDATES,MAIN,sim,code,get
from latent_certificate38 import certificate
from latent_risk_audit38 import numeric

R=D/"report"
CORE=("qualified_mrad","gain_mrad","bad","harm","changed")
OTHERS=(*MAIN[1:],"dev")
assert len(CORE)*len(OTHERS)==70


def source():
    return {**actor.signature(),**signed(__file__,CODE/"tools/r38/latent_certificate38.py",
                  CODE/"tools/r38/latent_risk_audit38.py")}


def quantity(x):
    y=x["change"]
    k,n=x["active"].shape
    assert y.shape==(k,n,13) and n%2==0 and k in (1,2,4)
    g=y[:,:,0]
    bad=(y[:,:,1:]>sim.EPS).any(-1)
    active=x["active"]
    anycase=lambda q:q.reshape(k,n//2,2).any(2)
    mean=lambda q:q.reshape(k,n//2,2).mean(2)
    return dict(gain_mrad=mean(g),qualified_mrad=mean(np.where(bad,0.,g)),bad=anycase(bad),
         harm=anycase(g< -sim.EPS),changed=anycase(active),exposed=anycase(active&bad),
         large=anycase((y[:,:,1:]>.01).any(-1)),arm_bad=mean(bad.astype("d")),
         charges=mean(x["paid"].sum(-1)),choices=mean((x["choice"]!=0).sum(-1)),
         worst=g.reshape(k,n//2,2).min(-1))


def test(x,level):
    values=quantity(x)
    touch=values["changed"].any(0)
    bad=values["exposed"].any(0)
    assert not (bad&~touch).any()
    a=certificate(len(touch),int(touch.sum()),int(bad.sum()),level)
    wealth,lower,ok=numeric(bad,touch,level)
    np.testing.assert_allclose([wealth,lower],[a["log_e"],a["lower"]],atol=1.e-10,rtol=0.)
    assert int(ok)==a["accepted"]
    return dict(**a,qualified_mrad=values["qualified_mrad"].mean(),gain_mrad=values["gain_mrad"].mean(),
         harm=int(values["harm"].any(0).sum()),any_bad=int(values["bad"].any(0).sum()),
         material=int(values["large"].any(0).sum()))


def order():
    rows=[]
    rank=[]
    for c in CANDIDATES:
        m,delay,limit=c
        cells=[test(get("select",code(c),k),.05/224.)for k in CAL[:4]]
        passes=sum(int(x["accepted"])for x in cells)
        q=[x["qualified_mrad"]for x in cells]
        rank.append(((passes,min(q),np.mean(q),-limit,-delay,int(m=="once")),c))
        for tag,cell in zip(CAL[:4],cells,strict=True):
            rows.append(dict(policy=code(c),group=tag,family=SPEC[tag][3],**cell))
    key,policy=max(rank)
    f=R/"delay_selection.csv"
    assert len(rows)==112
    export(f,rows)
    write(CHOOSE,dict(source=source(),calibration=sha(f),groups=CAL[:4],parents=2048,
        passes=key[0],eligible=bool(key[0]==4),floor=key[1],mean=key[2],candidate=policy,
        index=sha(actor.data.LOCK),family=224))
    print("selection",policy,key,flush=True)


def verify():
    proposal=read(CHOOSE)
    assert proposal["calibration"]==sha(R/"delay_selection.csv")
    c=tuple(proposal["candidate"])
    detail=[dict(policy=code(c),group=k,family=SPEC[k][3],**test(get("review","selected",k),.05/8.))for k in CAL[4:]]
    f=R/"delay_review.csv"
    export(f,detail)
    ok=all(v["accepted"]for v in detail)
    write(REVIEW,dict(rule=c,choice=sha(CHOOSE),hash=sha(f),source=source(),parents=2048,passes=int(ok),
                      both=int(ok and proposal["eligible"]),groups=CAL[4:],family=8))
    print("verified",c,ok,[v["risk"]for v in detail],flush=True)


def contrast(a):
    assert a.shape==(8,512,5)
    delta=a.mean((0,1))
    radius=student.isf(.025/70.,511)*np.sqrt(a.var(1,ddof=1).sum(0)/512)/8.
    return [dict(metric=k,parents=4096,family=70,point=delta[j],lower=delta[j]-radius[j],upper=delta[j]+radius[j],
           positive=int((a[...,j]>1.e-10).sum()),negative=int((a[...,j]<-1.e-10).sum()),
           degenerate=int(radius[j]==0.))for j,k in enumerate(CORE)]


def report():
    verification=read(REVIEW)
    assert verification["choice"]==sha(CHOOSE)
    controls=[]
    summary=[]
    stress=[]
    effects=[]
    gates=[]
    pairs=[]
    collection=defaultdict(list)
    flags=[]
    ticks=("none","1-4","5-8","9-12","13-20")
    for tag in TEST:
        raw={m:get("loop",m,tag)for m in MAIN}
        reference=raw["selected"]["base"]
        count=0
        for j,scope in enumerate(("calibrated","unseen")):
            x={k:a[2*j:2*j+2]for k,a in raw["selected"].items()}
            row=test(x,.05/32.)
            flags.append(row["accepted"])
            gates.append(dict(group=tag,family=SPEC[tag][3],program=scope,**row))
        for m in MAIN:
            item=raw[m]
            np.testing.assert_array_equal(reference,item["base"])
            variables=quantity(item)
            names=[k for k in MAIN if actor.resolve("loop",k)==actor.resolve("loop",m)and k!=m]
            for name in names:
                for key in ("choice","change","command","plan"):
                    np.testing.assert_array_equal(raw[name][key],item[key])
            collection[m].append(np.column_stack([variables[k].mean(0)for k in CORE]))
            for i,program in enumerate(KINDS):
                case=dict(group=tag,family=SPEC[tag][3],program=program,method=m)
                changes=int(variables["changed"][i].sum())
                violations=int(variables["exposed"][i].sum())
                gain=variables["gain_mrad"][i]
                controls.append(dict(**case,parents=len(gain),triggers=changes,failures=violations,
                   risk=violations/changes if changes else "",base=reference[i,:,0].mean(),
                   lower_five=np.sort(gain)[:26].mean(),minimum=variables["worst"][i].min(),
                   **{k:z[i].mean()for k,z in variables.items()}))
                first=item["first"][i]
                indexes=np.searchsorted([-1,3,7,11,19],first)
                assert indexes.max()<5
                hits=np.bincount(indexes,minlength=5)
                assert hits.sum()==len(first)
                stress.append(dict(**case,arms=len(first),average_first=(first[first>=0]+1).mean()
                        if (first>=0).any()else "",**dict(zip(ticks,hits,strict=True))))
                for j,name in enumerate(sim.COST_NAMES[1:]):
                    delta=item["change"][i,:,j+1]
                    effects.append(dict(**case,measure=name,arms=len(delta),increase=int((delta>sim.EPS).sum()),
                      mean=delta.mean(),positive=delta.clip(min=0.).mean(),q95=np.quantile(delta,.95),
                      worst=delta.max()))
            count+=1
        assert count==14
        collection["dev"].append(np.zeros((512,len(CORE))))
        print(tag,count,flush=True)
    anchor=np.stack(collection["selected"])
    for name in OTHERS:
        for record in contrast(anchor-np.stack(collection[name])):
            pairs.append(dict(against=name,**record))
    for m in MAIN:
        for key in ("all",*KINDS):
            a=[r for r in controls if r["method"]==m and key in ("all",r["program"])]
            assert len(a)==(32 if key=="all"else 8)
            n=sum(x["triggers"]for x in a)
            fail=sum(x["failures"]for x in a)
            summary.append(dict(method=m,program=key,parents=4096,conditions=len(a),
                     triggered_programs=n,failed_programs=fail,conditional_per_program=fail/n if n else "",
                     **{k:np.mean([r[k]for r in a])for k in (*variables.keys(),"base","lower_five")},
                     worst_arm=min(r["minimum"]for r in a)))
    assert len(gates)==16 and len(pairs)==70
    results={"cells":controls,"summary":summary,"pairs":pairs,"clock":stress,"burden":effects,"checks":gates}
    for name,rows in results.items():
        export(R/("delay_"+name+".csv"),rows)
    write(R/"delay_results.json",dict(selection=sha(CHOOSE),verification=sha(REVIEW),
           selected=read(CHOOSE)["candidate"],eligible_review=verification["both"],inspections=sum(flags),necessary=16,
           full=int(all(flags)and verification["both"]),results={k:len(v)for k,v in results.items()},sources=source()))
    print("passes",sum(flags),len(flags),flush=True)


if __name__=="__main__":
    {"select":order,"review":verify,"report":report}[sys.argv[1]]()
