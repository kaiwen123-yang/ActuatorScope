"""Replay costs, old and new gates, the causal 64-parent panel and software timing."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .gate import (LOOP, P, RESULTS, calibrate, check, decisions, digest, dump,
                   fit_both, pick, read, scores)
from .run import collect

PREFIX = "p14_risk_"
STATS = PREFIX+"stats.npz"
RECEIPT = PREFIX+"receipt.json"
NA = "NA"
EPS = P["eps"]


def json_hash(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def export(work, out):
    check(out != RESULTS, "rebuild into an external directory")
    out.mkdir(parents=True, exist_ok=True)
    a, sets = {}, {}
    for split in ("cal","evaluation","roll"):
        sets[split] = read(work/split/"set.done")
        for key, value in collect(work, split).items():
            a[split+"_"+key] = value
    timing = read(work/"timer.done")
    check(digest(work/"timer.npz") == timing["sha"] and timing["exit"] == 0, "timing integrity")
    with np.load(work/"timer.npz", allow_pickle=False) as timer:
        a["time_ns"] = timer["ns"]
    check(all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in a.values()), "numeric only")
    np.savez_compressed(out/STATS, **a)
    info = dict(protocol=read(work/"protocol.lock"), weights=read(work/"weights.done"),
                calibration=read(work/"calibration.lock"), partitions=sets, timer=timing,
                stats=digest(out/STATS))
    (out/RECEIPT).write_text(dump(info)+"\n", encoding="utf-8")


def inputs(out, previous):
    cfg = read(out/RECEIPT)
    setup, cal, partitions = (cfg[k] for k in ("protocol","calibration","partitions"))
    check(cfg["stats"] == digest(out/STATS) and setup["settings"] == json_normal(P), "published panel")
    check(setup["raw_hash"] == digest(previous/"p13_locked_stats.npz") and
          setup["seen_hash"] == digest(previous/"p13_switch_stats.npz"), "old inputs")
    check(setup["checkpoint"] == read(previous/"p13_switch_receipt.json")["checkpoint"], "bridge version")
    check(json_hash(setup) == cfg["weights"]["protocol"] == cal["protocol"] == partitions["cal"]["key"],
          "model freeze")
    check(cfg["weights"]["sha"] == cal["weights"] and cal["cal"] == json_hash(partitions["cal"]),
          "calibration binding")
    check(json_hash(cal) == partitions["evaluation"]["key"] == cfg["timer"]["settings"]["lock"],
          "early opening or stale calibration")
    for name, count in (("cal",128), ("evaluation",512), ("roll",64)):
        part = partitions[name]
        check(part["exit"] == 0 and part["parents"] == count and len(part["blocks"])*8 == count,
              "population")
        for i, b in enumerate(part["blocks"]):
            check(b["exit"] == 0 and b["split"] == name and b["start"] == i*8, "block order")
            if name == "roll":
                check(b["config"]["lock"] == json_hash(cal) and
                      b["config"]["initial"] == partitions["evaluation"]["blocks"][i]["sha"], "closed pairing")
            else:
                check(b["key"] == part["key"], "unfrozen block")
    weights = fit_both(previous)
    with np.load(out/STATS, allow_pickle=False) as z:
        def split(name):
            return {k[len(name)+1:]:z[k] for k in z.files if k.startswith(name+"_")}
        c,e,r,ns = split("cal"), split("evaluation"), split("roll"), z["time_ns"]
    limits = calibrate(c["gn"],c["bill"],c["actual"],c["task"],weights)
    for k in limits:
        np.testing.assert_allclose(limits[k], cal["limits"][k], atol=1e-9, rtol=1e-9)
    with np.load(previous/"p13_switch_stats.npz",allow_pickle=False) as z:
        dev = dict(gn=z["R_pick"][:,0].astype(int), signed=z["R_pick"][:,1].astype(int),
                   actual=z["R_actual"], bill=z["R_bridge"], task=np.arange(8192)//8%4)
    return {"seen":dev, "cal":c, "evaluation":e}, r, ns, weights, cal["limits"]


def json_normal(obj):
    import json
    return json.loads(dump(obj))


def top(a):
    return np.sort(a)[-int(np.ceil(len(a)*.01)):].mean()


def mean(x, subset):
    return x[subset].mean() if subset.any() else NA


def intervals(a, b):
    d = (a-b).reshape(-1,8).mean(1)
    n = len(d)
    g = np.random.default_rng(P["bootstrap"])
    batches = []
    for _ in range(40):
        draws = g.integers(n, size=(P["draws"]//40,n))
        batches.append(d[draws].mean(1))
    lo,hi = np.percentile(np.concatenate(batches),[2.5,97.5])
    without = (d.sum()-d)/(n-1)
    return dict(delta_mrad=d.mean(), lo=lo, hi=hi, better_parents=int((d< -EPS).sum()),
                worse_parents=int((d>EPS).sum()), tied_parents=int((np.abs(d)<=EPS).sum()),
                leave_min=without.min(), leave_max=without.max(), tail_delta_mrad=top(a)-top(b))


def one_shot(split, z, weights, limits):
    gn, signed, bill, task, actual = (z[k] for k in ("gn","signed","bill","task","actual"))
    n = {"seen":1024, "cal":128, "evaluation":512}[split]
    check(actual.shape == bill.shape == (n*8,49) and np.isfinite(actual).all(), "one-shot scores")
    np.testing.assert_array_equal(task, np.arange(n*8)//8%4)
    picks = decisions(gn,signed,bill,task,weights,limits)
    b, gap, predicted = scores(gn,bill,task,weights)
    optimum = actual.min(1)
    values = {k:pick(actual,a) for k,a in picks.items()}
    disputed = b != gn
    near = disputed & (gap <= P["tie"])
    rows, pairs, records, extremes = [],[],[],[]
    for method, a in picks.items():
        check(np.isin(a, np.arange(49)).all(), "invalid ID")
        v = values[method]
        err = v-optimum
        delta = v-values["gn"]
        changed = a != gn
        relative = delta>P["harm"]
        high = err>P["absolute"]
        new = high & ((values["gn"]-optimum) <= P["absolute"])
        rescued = ~high & ((values["gn"]-optimum) > P["absolute"])
        for t in range(5):
            take = (task == t-1) if t else task>=0
            active = take & changed
            def count(mask):
                return int((take & mask).sum())
            def parents(mask):
                return int((take & mask).reshape(n,8).any(1).sum())
            rows.append(dict(split=split, task=t, method=method, parents=int(take.sum())//8,
                histories=int(take.sum()), disputed=count(disputed), near=count(near), switches=count(changed),
                first_changed=count(a//7 != gn//7), near_switched=count(near & changed),
                worse=count(delta>EPS), better=count(delta< -EPS), tied_switch=count(changed & (abs(delta)<=EPS)),
                conditional_harm=mean(delta>EPS,active), relative_over1=count(relative),
                relative_parents=parents(relative), over5=count(high), new_over5=count(new), rescued=count(rescued),
                switched_over5=count(changed & high), retained_over5=count(~changed & high),
                union=count(relative | new), union_parents=parents(relative | new),
                strict_union_parents=parents(relative | (changed & high)),
                harm_sum_mrad=np.maximum(0.,delta[take]).sum(), benefit_sum_mrad=np.maximum(0.,-delta[take]).sum(),
                peak_harm_mrad=delta[take].max(), tracking_mrad=v[take].mean(), regret_mrad=err[take].mean(),
                tail_n=int(np.ceil(take.sum()*.01)), worst1_mrad=top(err[take]), max_mrad=err[take].max()))
        if split in ("seen","evaluation") and method in ("guard","bridge","legacy","risk_raw"):
            for kind, value in (("harm",delta),("regret",err),("benefit",-delta)):
                for pos,i in enumerate(np.argsort(-value,kind="stable")[:5],1):
                    extremes.append(dict(split=split, method=method, metric=kind, rank=pos, parent=int(i)//8, history=int(i)%8,
                        task=int(task[i])+1, GN4=gn[i], bridge=b[i], chosen=a[i], gap_mrad=gap[i],
                        risk_score=predicted[i,1], guarded=picks["guard"][i],
                        guard_change_mrad=values["guard"][i]-values["gn"][i],
                        actual_change_mrad=delta[i], regret_mrad=err[i]))
    for i in range(n):
        sl = slice(i*8,i*8+8)
        records.append(dict(split=split,parent=i,task=i%4+1,oracle_mrad=optimum[sl].mean(),
                            **{k:(x[sl]-optimum[sl]).mean() for k,x in values.items()}))
    if split != "cal":
        comparisons = [("guard",m) for m in picks if m!="guard"]
        comparisons += [("bridge","gn"),("margin","bridge"),("risk_raw","legacy"),("guard","legacy_margin")]
        for m,ref in dict.fromkeys(comparisons):
            for t in range(5):
                take = (task == t-1) if t else task>=0
                pairs.append(dict(split=split,task=t,method=m,reference=ref,parents=int(take.sum())//8,
                    **intervals((values[m]-optimum)[take],(values[ref]-optimum)[take])))
    # A posteriori accounting only. Do not change the decision, threshold or tie band.
    breakdown = []
    relative = values["bridge"]-values["gn"]
    reg_gn = values["gn"]-optimum
    reg_b = values["bridge"]-optimum
    for name in ("legacy", "margin", "risk_raw", "guard"):
        active = picks[name] != gn
        groups = {"agreed":~disputed, "near_accepted":near & active, "near_denied":near & ~active,
                  "far_accepted":disputed & ~near & active, "far_denied":disputed & ~near & ~active}
        np.testing.assert_array_equal(np.sum(list(groups.values()),axis=0),1)
        for tag,idx in groups.items():
            def count(flag):
                return int((idx&flag).sum())
            breakdown.append(dict(split=split,method=name, stratum=tag, population=len(gn), histories=int(idx.sum()),
                parents=int(idx.reshape(n,8).any(1).sum()), first_change=count(gn//7 != b//7),
                better=count(relative< -EPS), worse=count(relative>EPS), tied=count(abs(relative)<=EPS),
                relative_over1=count(relative>1), new_over5=count((reg_b>5)&(reg_gn<=5)),
                rescued=count((reg_b<=5)&(reg_gn>5)), gain_sum_mrad=np.maximum(0.,-relative[idx]).sum(),
                harm_sum_mrad=np.maximum(0.,relative[idx]).sum(),
                bridge_delta_all_mrad=relative[idx].sum()/len(gn),
                realized_delta_all_mrad=(values[name]-values["gn"])[idx].sum()/len(gn)))
    return dict(summary=rows, pairs=pairs, parents=records, extremes=extremes, breakdown=breakdown)


def timing(keys):
    rows = []
    for name,v in keys.items():
        check((v >= 0).all(), "timer range")
        us = v.astype(float)/1000
        rows.append(dict(operation=name, n=len(v), median_us=np.median(us), p95_us=np.percentile(us,95),
                         p99_us=np.percentile(us,99), p999_us=np.percentile(us,99.9),
                         maximum_us=us.max(), over_1ms=int((us>1000).sum())))
    return rows


def closed(z, roll, ns, weights, limits):
    actions = roll["trace"].astype(int)
    val = roll["rms"]
    n = P["loop_parents"]
    check(actions.shape == (n*8,5,12,5) and val.shape == (n*8,5), "closed traces")
    check(np.isin(actions[:,:,:,0], np.arange(49)).all() and np.isfinite(val).all(), "action validity")
    first = decisions(z["gn"],z["signed"],z["bill"],z["task"],weights,limits)
    actual = z["actual"][:n*8]
    methods = {k:i for i,k in enumerate(LOOP)}
    rows, pairs, parents, transfer = [],[],[],[]
    for m, j in methods.items():
        proposed = first[m.removesuffix("_first")][:n*8]
        np.testing.assert_array_equal(actions[:,j,0,0], proposed)
        slot = 1 if m=="gn" else (2 if m.startswith("bridge") else 3)
        np.testing.assert_array_equal(actions[:,j,0,0],actions[:,j,0,slot])
        follow = 1 if m.endswith("_first") else slot
        np.testing.assert_array_equal(actions[:,j,1:,0],actions[:,j,1:,follow])
        common = (actions[:,j,:,0]//7 == actions[:,0,:,0]//7).all(1)
        np.testing.assert_array_equal(val[common,j],val[common,0])
        changed = actions[:,j,:,0]//7 != actions[:,j,:,1]//7
        diff = val[:,j]-val[:,0]
        for task in range(5):
            take = (z["task"][:n*8] == task-1) if task else np.ones(n*8,bool)
            x = val[take,j]
            first_changed = changed[take,0]
            rows.append(dict(method=m,task=task,parents=len(x)//8,episodes=len(x),ticks=len(x)*12,
                first_changed=int(first_changed.sum()), changed_vs_own_GN4=int(changed[take].sum()),
                same_sequence=int(common[take].sum()), improved=int((diff[take]< -EPS).sum()),
                worsened=int((diff[take]>EPS).sum()), worse_over1=int((diff[take]>1.).sum()),
                worse_over5=int((diff[take]>5.).sum()), peak_harm_mrad=diff[take].max(),
                tracking_mrad=x.mean(), tail_n=int(np.ceil(len(x)*.01)), worst1_mrad=top(x), worst_mrad=x.max()))
        if m.endswith("_first"):
            plan_delta = pick(actual,proposed)-pick(actual,first["gn"][:n*8])
            opposite = ((plan_delta<-EPS) & (diff>EPS)) | ((plan_delta>EPS) & (diff< -EPS))
            transfer.append(dict(method=m,episodes=len(diff),different_pair=int((proposed!=first["gn"][:n*8]).sum()),
                different_first=int(changed[:,0].sum()), different_full_cost=int((abs(plan_delta)>EPS).sum()),
                different_realized=int((abs(diff)>EPS).sum()), opposite=int(opposite.sum()),
                plan_change_mrad=plan_delta.mean(), first_only_change_mrad=diff.mean()))
    for i in range(n):
        parents.append(dict(parent=i,task=i%4+1,**{k:val[i*8:i*8+8,j].mean() for k,j in methods.items()}))
    for a,b in (("bridge_first","gn"),("guard_first","gn"),("guard_first","bridge_first"),
                ("bridge","gn"),("guard","gn"),("guard","bridge"),("guard","guard_first"),
                ("bridge","bridge_first")):
        for t in range(5):
            take = (z["task"][:n*8] == t-1) if t else np.ones(n*8,bool)
            pairs.append(dict(method=a,reference=b,task=t,parents=int(take.sum())//8,
                              **intervals(val[take,methods[a]], val[take,methods[b]])))
    check(len(ns)==P["ticks"] and roll["measured"].shape[1]==4, "timing count")
    times = timing(dict(gate_alone=ns, **dict(zip(("prepare","update_and_bridge","gate_in_loop",
                                                    "through_decision"),roll["measured"].T))))
    return dict(closed=rows, closed_pairs=pairs, closed_parents=parents, attribution=transfer, timing=times)


def run(out, work, previous):
    if work:
        export(work,out)
    panels,roll,ns,weights,limits=inputs(out,previous)
    tables = {}
    for name,z in panels.items():
        for k,values in one_shot(name,z,weights,limits).items():
            tables.setdefault(k,[]).extend(values)
    tables.update(closed(panels["evaluation"],roll,ns,weights,limits))
    for k,rows in tables.items():
        p = out/f"{PREFIX}{k}.csv"
        if work:
            with p.open("w",encoding="utf-8",newline="") as f:
                w = csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
                w.writeheader()
                for row in rows:
                    w.writerow({k:f"{v:.12g}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
        with p.open(encoding="utf-8",newline="") as f:
            for i,(row,saved) in enumerate(zip(rows,csv.DictReader(f),strict=True)):
                check(row.keys()==saved.keys(), "columns")
                for key,v in row.items():
                    good=(abs(float(saved[key])-v)<1e-8*(1+abs(v)) if isinstance(v,(float,np.floating))
                          else str(v)==saved[key])
                    check(good, f"{p.name} {i} {key}")
        print("PASS",k,len(rows),flush=True)
    if work:
        (out/"score.done").write_text(dump(dict(exit=0,code=digest(Path(__file__)),
                                        outputs={p.name:digest(p) for p in out.glob(PREFIX+"*")})))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,default=RESULTS)
    p.add_argument("--work",type=Path)
    p.add_argument("--out",type=Path,default=RESULTS)
    args=p.parse_args()
    run(args.out,args.work,args.previous)
