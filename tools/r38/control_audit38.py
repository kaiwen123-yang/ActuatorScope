"""Re-evaluate fully executed traces. Do not use the planner's scores or candidates as truth."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t
from core38 import D, DOC, LOOP, SPEC, read, write, load, sha, checked
from training_report38 import emit
from closed38 import advance, begin, COST_NAMES, EPS

C=D/"control"
X=D/"directions"
TAGS=[]
for i,case in enumerate(("ordinary","heavy","restart","future","external_mix")):
    name="direction_"+LOOP[i]
    SPEC[name]=(3801660+i,256,160,case)
    TAGS.append(name)


def source(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def recompute(x,history,ref):
    q=x[:,:,4]
    s=x[:,:,5]
    i=x[:,:,6]
    def rms(v):
        return np.linalg.norm(v,axis=1)/np.sqrt(v.shape[1])
    def both(v):
        return abs(v).max(1),rms(v)
    extra=[]
    for j in (7,9):
        extra.extend([x[:,:,j].max(1),np.sqrt(x[:,:,j+1].mean(1))])
    return np.column_stack([rms(q-ref)*1.e3,*both(i),*both(s),
             *both(np.hstack([history[:,:,5],i])),*both(np.hstack([history[:,:,4],s])),*extra])


def compare(r,truth):
    x=truth
    n=len(x)
    assert int(r["parents"])==n
    q=-t.ppf(.025/int(r["family"]),n-1)
    width=q*np.linalg.norm(x-x.mean())/np.sqrt(n*(n-1))
    expected=np.array([x.mean(),x.mean()-width,x.mean()+width])
    got=np.array([float(r[k]) for k in ("benefit","low","high")])
    np.testing.assert_allclose(got,expected,rtol=0,atol=1.e-9)
    assert (expected[1]>0)==int(r["good"]) and (expected[2]<0)==int(r["bad"])


def single(tag,key,extended,base,history,ref):
    if extended:
        path=X/f"{key}_{tag}.npz"
        f=path.with_suffix(".trajectory.npz")
    else:
        f=C/"traces"/f"{tag}_{key}.npz"
        path=f.with_name(f.stem+"_ledger.npz")
    meta=read(f.with_suffix(".json") if not extended else path.with_suffix(".json"))
    assert sha(path)==meta["sha" if extended else "ledger"] and sha(f)==meta["trajectory"]
    a=load(path)
    trace=load(f,"trace","decision")
    y=trace["trace"]
    assert np.isfinite(y).all()
    estimate=recompute(y,history,ref)
    delta=estimate-base
    delta[:,0]*=-1.
    np.testing.assert_allclose(base,a["baseline"],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(delta,a["total"],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(delta,a["marginal"].sum(1),atol=1.e-10,rtol=0)
    assert (trace["decision"][:,:,3:7]<=EPS+1.e-8).all()
    assert not np.any((a["first"]>=0)&(a["first"] < np.arange(0,16,4)[None]+(4 if extended else int(meta["lag"]))))
    return delta,y[:,:,0],a["fork"],np.max(abs(delta-a["total"]))


def reduction(delta,changed):
    def anyarm(v):
        return v.reshape(-1,2).any(1).astype(float)
    def both(v):
        return v.reshape(-1,2).mean(1)
    a=delta[:,0]
    b=(delta[:,1:]>EPS).any(1)
    values={key:both(delta[:,i]) for i,key in enumerate(COST_NAMES)}
    values.update(gain_mrad=both(a),eligible_mrad=both(a*(~b)),violate=anyarm(b),trigger=anyarm(changed),
        harm=anyarm(a < -EPS),active=both(changed),affected=both(changed&b),excess01=anyarm((delta[:,1:]>.01).any(1)))
    return values


def validate(table,values,extended):
    for r in table:
        name=r["method" if extended else "model"]
        lag=4 if extended else int(r["lag"])
        rule=r["policy" if extended else "rule"]
        a=values[name,lag,rule]
        for k in set(a)&set(r):
            np.testing.assert_allclose(float(r[k]),a[k].mean(),atol=1.e-9,rtol=0.)
        assert int(r["seeds"])==a["gain_mrad"].shape[0]
        expected=a["affected"].sum()/a["active"].sum()
        np.testing.assert_allclose(expected,float(r["conditional" if extended else "conditional_arm"]))
        if not extended:
            assert int(r["changed_count"])==int(2*a["active"].sum())
            assert int(r["bad_changed_count"])==int(2*a["affected"].sum())


def stats(tag,values,results,extended):
    def v(m,rule,k,lag):
        return values[m,lag,rule][k].mean(0)
    for filename,rows in results.items():
        if filename in ("risk","first","directions","control"):
            continue
        for r in rows:
            if r["group"]!=tag:
                continue
            k,m,b,lag,label=r["metric"],r["model"],r["other"],int(r["lag"]),r["contrast"]
            if filename.endswith("_interaction"):
                a,c=("contrast","fixed") if extended else ("reserve","mean")
                d=(v(m,a,k,lag)-v(m,c,k,lag))-(v(b,a,k,lag)-v(b,c,k,lag))
            elif extended or filename.endswith("_rules"):
                d=v(m,label,k,lag)-v(m,b,k,lag)
            else:
                d=v(m,"mean",k,lag)-v(b,"mean",k,lag)
            sign=1 if k in ("gain_mrad","eligible_mrad","track_mrad","trigger") else -1
            compare(r,sign*d)


def run(extended):
    folder=X if extended else C
    desc="directions" if extended else "control"
    entries=read(DOC/("directions.json" if extended else "loops.json"))
    names=[desc,desc+"_primary",desc+"_interaction"]
    if not extended:
        names+=["control_rules","control_other","risk","first"]
    results={k:source(folder/(k+".csv")) for k in names}
    counts=list(map(len,results.values()))
    assert counts==([85,100,45] if extended else [185,490,20,300,175,6,125])
    cases=0
    executions=0
    largest=0.
    ordered=[]
    for tag in TAGS if extended else (*LOOP,"risk1","risk2"):
        v=checked(tag,"visible",("cmd","packet","ref"))
        h=checked(tag,"teacher",("past","noise","x","z"))
        ref=v["ref"][:,:20].astype("d")
        n=len(ref)
        baseline=advance(tag,begin(v,h),ref,h["z"],h["noise"][:,:20],np.zeros((n,1,20),"f"))[0][:,0]
        base=recompute(baseline,h["past"],ref)
        batches=defaultdict(dict)
        for key,spec in entries.items():
            if not extended and tag not in spec["tags"]:
                continue
            delta,u,fork,gap=single(tag,key,extended,base,h["past"],ref)
            cases+=1
            executions+=n
            largest=max(largest,gap)
            change=abs(u-baseline[:,:,0])>EPS
            np.testing.assert_array_equal(np.where(change.any(1),change.argmax(1),-1),fork)
            group=(spec["method"],spec.get("lag",4),spec["rule"])
            assert spec["seed"] not in batches[group]
            batches[group][spec["seed"]]=reduction(delta,change.any(1))
        values={k:{s:np.stack([b[j][s] for j in sorted(b)]) for s in next(iter(b.values()))} for k,b in batches.items()}
        print(tag,sum(map(len,batches.values())),len(values),flush=True)
        if tag.startswith("risk"):
            inds=np.random.default_rng([38047,SPEC[tag][0]]).integers(0,3,n//2)
            for r in results["risk"]:
                if r["group"]!=tag:
                    continue
                x=values["joint",4,r["rule"]]
                trigger=x["trigger"][inds,np.arange(n//2)]>0
                bad=x["violate"][inds,np.arange(n//2)][trigger]
                assert int(r["trigger"])==trigger.sum() and int(r["bad"])==bad.sum()
                assert int(r["criterion"])==int(len(bad)>=n*.05 and bad.mean()<=.20)
                if tag=="risk1" and int(r["criterion"]):
                    ordered.append((float(r["tracking_mrad"]),r["rule"]))
                if tag=="risk2":
                    assert int(r["selected_prior"])==int(bool(ordered) and r["rule"]==max(ordered)[1])
        else:
            rows=[r for r in results[desc] if r["group" if extended else "tag"]==tag]
            validate(rows,values,extended)
            stats(tag,values,results,extended)
    assert (len(entries),cases,executions)==((41,205,104960) if extended else (95,493,523264))
    for name,data in results.items():
        emit(name,data)
    write(DOC/(desc+"_audit.json"),dict(source=sha(__file__),jobs=len(entries),cases=cases,
            arm_executions=executions,output_rows=dict(zip(names,counts)),maximum_absolute_cost_gap=largest))
    print(desc,cases,executions,largest)


if __name__=="__main__":
    run(False)
    run(True)
