"""Parent-paired comparisons and first-request attribution after all decisions were locked."""
import csv
import sys
import numpy as np
from scipy.stats import t as student, beta

from core38 import D, DOC, SPEC, LOOP, SEEDS, sha, read, write, load
from closed38 import pair, costs, effects, verify, export, COST_NAMES, EPS, WORK
from planner38 import MAIN, METHODS, PANEL, RULES

METRICS = ("gain_mrad","eligible_mrad","violate","harm","trigger")
TIMES = ("4","0")
FOLDER = WORK/"traces"


def one(tag,m,seed,lag,rule,base):
    token = f"{tag}_{m}_{seed}_{lag}_{rule}"
    meta = read(FOLDER/(token+".json"))
    f,g = FOLDER/(token+".npz"),FOLDER/(token+"_ledger.npz")
    assert sha(f)==meta["trajectory"] and sha(g)==meta["ledger"]
    record = load(f,"decision","offers","query_seconds")
    ledger = load(g)
    d = ledger["total"]
    a = d[:,0]
    any_arm = lambda x: np.maximum(x[0::2],x[1::2]).astype(float)
    burden = (d[:,1:]>EPS).any(1)
    trigger = ledger["fork"]>=0
    assert d.shape==(SPEC[tag][1]*2,13)
    out = {k:pair(d[:,i]) for i,k in enumerate(COST_NAMES)}
    out.update(gain_mrad=pair(a),eligible_mrad=pair(np.where(burden,0.,a)),violate=any_arm(burden),
               harm=any_arm(a< -EPS),trigger=any_arm(trigger),both=any_arm(burden&trigger),
               intersection=any_arm(burden)*any_arm(trigger),changed=pair(trigger.astype(float)),
               excess=pair((trigger&burden).astype(float)),sensor=any_arm((d[:,1:5]>EPS).any(1)),
               whole=any_arm((d[:,5:9]>EPS).any(1)),grid=any_arm((d[:,9:]>EPS).any(1)),
               excess01=any_arm((d[:,1:]>.01).any(1)),arm_gain=pair(np.where(trigger,a,0.)),
               positive=pair(((a>.01)&~burden).astype(float)),base_track=pair(ledger["baseline"][:,0]))
    for j in range(4):
        x = ledger["marginal"][:,j]
        switch = ledger["first"][:,j]>=0
        out[f"replaced{j}"] = pair(switch.astype(float))
        out[f"effect{j}"] = pair(x[:,0])
        out[f"extra{j}"] = pair((switch&(x[:,1:]>EPS).any(1)).astype(float))
        out[f"selected{j}"] = pair((record["decision"][:,j,0]>0).astype(float))
    np.testing.assert_allclose(sum(out[f"effect{j}"] for j in range(4)),out["gain_mrad"],rtol=0.,atol=3e-10)
    if base is not None:
        # A fixed menu is post-hoc at the first request only. Never divide rolling gains by this value.
        truth = effects(base[f"cost_{lag}"])
        safe = (truth[...,1:]<=EPS).all(-1)
        qualifies = safe&(truth[...,0]>.01)
        pred = record["offers"][:,0]
        predicted_safe = (pred[...,1:]<=EPS).all(-1)
        predicted_gain = pred[...,0]>.01
        selected = record["decision"][:,0,0].astype(int)
        idx = np.arange(len(truth)),selected
        positive = np.where(qualifies,truth[...,0],0.)
        chosen = positive[idx]
        values = {"best":positive.max(1),"chosen":chosen,"gain":truth[...,0][idx],
                  "offered":(selected!=0).astype(float),"accepted_bad":((selected!=0)&~safe[idx]).astype(float),
                  "available":qualifies.any(1).astype(float)}
        if rule=="mean":
            preserved = np.where(predicted_safe,positive,0.).max(1)
            ranked = np.where(predicted_safe&predicted_gain,positive,0.).max(1)
            values.update(lost_burden=values["best"]-preserved,lost_margin=preserved-ranked,
                          lost_choice=ranked-chosen)
            assert min(values["lost_choice"])>=-1.e-7
            np.testing.assert_allclose(positive.max(1)-chosen,
                values["lost_burden"]+values["lost_margin"]+values["lost_choice"],atol=1.e-8)
        out.update({"first_"+k:pair(v)for k,v in values.items()})
    return out,meta["seconds"]


def group(tag,m,lag,rule,base):
    data = [one(tag,m,seed,lag,rule,base) for seed in METHODS[m]]
    x = {k:np.stack([item[0][k]for item in data])for k in data[0][0]}
    assert all(np.isfinite(v).all() for v in x.values())
    return x, sum(v[1]for v in data)


def metrics(tag,m,lag,rule,b,seconds):
    n = SPEC[tag][1]
    mu = {k:float(np.mean(v))for k,v in b.items()}
    gain = b["gain_mrad"].mean(0)
    count = 2*n*len(METHODS[m])
    row = dict(tag=tag,model=m,lag=lag,rule=rule,parents=n,seeds=len(METHODS[m]),
               histories=count,cumulative_seconds=seconds)
    row.update({k:v for k,v in mu.items() if not k.startswith("first_")})
    row.update(worst_mrad=gain.min(),worst_parent=int(gain.argmin()),
               tail_mean_mrad=np.sort(gain)[:int(np.ceil(n*.05))].mean(),
               changed_count=int(round(mu["changed"]*count)),bad_changed_count=int(round(mu["excess"]*count)),
               conditional_arm=mu["excess"]/mu["changed"] if mu["changed"] else "",
               conditional_parent=mu["intersection"]/mu["trigger"] if mu["trigger"] else "",
               conditional_gain=mu["arm_gain"]/mu["changed"] if mu["changed"] else "",
               replacement_count=int(round(sum(mu[f"replaced{i}"]for i in range(4))*count)),
               harmful_replacements=int(round(sum(mu[f"extra{i}"]for i in range(4))*count)))
    return row


def pairtest(table,tag,model,reference,lag,label,metric,values,family):
    d = values.mean(0)
    assert len(d)==SPEC[tag][1]
    margin = student.ppf(1.-.025/family,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    table.append(dict(group=tag,model=model,other=reference,lag=lag,contrast=label,metric=metric,
                parents=len(d),family=family,benefit=d.mean(),low=d.mean()-margin,high=d.mean()+margin,
                good=int(d.mean()>margin),bad=int(d.mean() < -margin),
                helped=int((d>1e-9).sum()),harmed=int((d< -1e-9).sum()),
                seed1=values[0].mean(),seed2=values[1].mean() if len(values)>1 else "",
                seed3=values[2].mean() if len(values)>2 else ""))


def risk():
    rows = []
    selected = None
    for tag in ("risk1","risk2"):
        n = SPEC[tag][1]
        allocation = np.random.default_rng([38047,SPEC[tag][0]]).integers(0,len(SEEDS),n)
        candidates = []
        for rule in RULES:
            r,_ = group(tag,"joint",4,rule,None)
            sample = {k:v[allocation,np.arange(n)]for k,v in r.items()}
            active = sample["trigger"]>0
            count = active.sum()
            bad = int(sample["violate"][active].sum())
            proportion = bad/count if count else None
            accepted = bool(count>=.1*n and bad<=.20*count)
            if accepted:
                candidates.append((sample["gain_mrad"].mean(),rule))
            upper = beta.ppf(.975,bad+1,count-bad) if count>bad else 1.
            rows.append(dict(group=tag,rule=rule,n=n,trigger=int(count),bad=bad,
                        rate=proportion,coverage=count/n,exact_binomial_upper=upper if count else "",
                        criterion=int(accepted),selected_prior=int(rule==selected),
                        tracking_mrad=sample["gain_mrad"].mean(),eligible_mrad=sample["eligible_mrad"].mean()))
        if tag=="risk1":
            selected = max(candidates)[1] if candidates else None
    return rows


def report():
    index = read(WORK/"loop_ok.json")
    assert sum(index["runs"].values())==493 and len(index["receipts"])==95
    assert all(sha(WORK/"receipts"/(k+".json"))==v for k,v in index["receipts"].items())
    print("all branch decisions frozen",flush=True)
    primary,rules,interaction,descriptive,first,other = [],[],[],[],[],[]
    graph = read(DOC/"loops.json")
    variants = sorted(set((x["method"],x["lag"],x["rule"]) for x in graph.values()))
    for tag in LOOP:
        base = verify(tag)
        data = {}
        for m,lag,rule in variants:
            b,elapsed = group(tag,m,lag,rule,base)
            data[m,lag,rule] = b
            descriptive.append(metrics(tag,m,lag,rule,b,elapsed))
            if rule=="mean":
                first.append(dict(group=tag,model=m,lag=lag,
                    **{k[6:]:float(v.mean())for k,v in b.items()if k.startswith("first_")}))
        joint = data["joint",4,"mean"]
        for op in MAIN:
            for key in (*COST_NAMES,"violate"):
                sgn = 1 if key=="track_mrad" else -1
                pairtest(primary,tag,"joint",op,4,"same_mean",key,
                         sgn*(joint[key]-data[op,4,"mean"][key]),490)
        for op in ("blind","unpaired","fixedmass","retain","cloud","port","gru37"):
            for key in METRICS:
                sgn = -1 if key in ("harm","violate") else 1
                pairtest(other,tag,"joint",op,4,"secondary",key,sgn*(joint[key]-data[op,4,"mean"][key]),175)
        for name in PANEL:
            for lag in (0,4):
                for rule in ("reserve","strict"):
                    for key in METRICS:
                        sgn = -1 if key in ("harm","violate") else 1
                        pairtest(rules,tag,name,"mean",lag,rule,key,
                                 sgn*(data[name,lag,rule][key]-data[name,lag,"mean"][key]),300)
        for op in ("gru","hot"):
            for key in ("gain_mrad","eligible_mrad"):
                value = lambda m:data[m,4,"reserve"][key]-data[m,4,"mean"][key]
                pairtest(interaction,tag,"joint",op,4,"reserve_minus_mean",key,value("joint")-value(op),20)
        print(tag,len(primary),len(rules),flush=True)
    assert (len(primary),len(rules),len(interaction),len(other))==(490,300,20,175)
    for key,d in [("control",descriptive),("control_primary",primary),("control_rules",rules),
                  ("control_interaction",interaction),("control_other",other),("first",first),("risk",risk())]:
        export(WORK/(key+".csv"),d)
    print("report complete",flush=True)


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="check":
        tag = "track"
        ref = verify(tag)
        for name in ["cloud","hot"]:
            for rule in (RULES if name=="hot" else RULES[:1]):
                b,seconds = group(tag,name,4,rule,ref)
                assert len(metrics(tag,name,4,rule,b,seconds))>25
        print("checked 4 physical readouts")
    else:
        if sys.argv[1:]==["after"]:
            from after38 import wait_stage, run
            wait_stage("loops")
            run("loop_queue38.py","verify")
        report()
