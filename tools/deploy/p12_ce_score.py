"""Independent audit of P12CE. Public summaries can be checked using NumPy alone."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from p12_score import NA, raw, independent, rms, quantiles, ROOT
from study import csv_bytes, encode, atomic, digest, longest

OUT = "p12_control_ce_"


def counts(data, n):
    """Count diagnostic candidates and actual 1 ms transitions, per explanation."""
    result = []
    for i in range(n):
        p, g = data["plan"][i], data["gain"][i]
        by_step = []
        for k in range(0, 200, 17):
            # All terminal padding is identical, so it need not be compared.
            a = [(*u[k:k+17], gain) for u, gain in zip(p,g)]
            b = [(*u[k+17:], gain) for u, gain in zip(p,g)]
            first, tail = len(set(a)), len(set(b))
            active = first*tail-len(set(zip(a,b)))
            work = 7*200+(first*17 + active*183 if active else 0)
            by_step.append((first, tail, active, work))
        result.append(by_step)
    values = np.array(result)
    rows = []
    for task in range(5):
        mask = (np.arange(n)//8%4 == task-1) if task else np.ones(n,bool)
        f, t, k, actual = values[mask].transpose(2, 0, 1)
        nominal = 7*200+7*17+49*183
        rows.append(dict(task=task,histories=int(mask.sum()),ticks=f.size,
                         first=f.mean(),tail=t.mean(),missing=k.mean(),zero=int((k==0).sum()),
                         dense_steps=nominal*f.size,compact_steps=int(actual.sum()),
                         saving=1.-actual.mean()/nominal))
    return rows


def evidence(run, q_done, fixed):
    from p12_ce import rebuild, libraries
    from p12_runtime import sim, digest as file_sha
    cfg, data, lock = raw(run)
    mode, n = cfg["mode"], cfg["parents"]*8
    libs = libraries(run)
    assert file_sha(sim.SRC)==cfg["code"]["p11_step.cpp"]
    if mode=="repeat":
        assert cfg["input"]==file_sha(q_done)
        plant = rebuild(q_done,n//8)
        offset=0
    else:
        assert mode=="sharing" and cfg["fixed_lock"]==file_sha(fixed/"prediction.lock.json")
        assert file_sha(sim.WORK/"validation.npz")==cfg["input"]
        plant = sim.load("validation",private=True)
        offset=512
        prior, original, _ = raw(fixed)
        index = prior["methods"].index("weight49")
        for k in ("actions", "ideal"):
            for a in data[k]:
                np.testing.assert_array_equal(a, original[k][index,:n])
    ps, ts = [], []
    for m, key in enumerate(cfg["methods"]):
        fields = {k: data["trace"][m,:,:,j] for j,k in enumerate(cfg["fields"])}
        status = fields["status"]
        valid = np.isfinite(status)
        assert valid[:,0].all() and np.array_equal(valid[:,1:],status[:,:-1]<2)
        service = sum(fields[k+"_ns"] for k in ("fit","base","extra","adjust"))/1.e6
        budget = np.where(np.arange(12)==0, 18., cfg["limits_ms"][m])
        complete = (fields["full_ready_ns"] <= 0) & (service <= budget)
        backup = (fields["base_ready_ns"] <= 0) & (
            (fields["fit_ns"]+fields["base_ns"])*1.e-6 <= budget)
        expected = np.where(complete,0,np.where(backup,1,2))
        np.testing.assert_array_equal(status[valid], expected[valid])
        timing = fields["last_ns"]/1.e6
        timed = data["truth"][m]
        ideal = data["ideal"][m]
        act = data["actions"][m]
        good = independent(plant, fields["chosen"], timed)
        assert independent(plant, act, ideal).all()
        np.testing.assert_array_equal(~good, (status==2).any(1))
        ref = plant["ref"][:n]
        one = plant["labels"][np.arange(n),act[:,0]]
        for i in range(n//8):
            sl = slice(i*8,i*8+8)
            kept = good[sl]
            actual = rms(timed[sl][kept]-ref[sl][kept])
            ps.append(dict(panel=mode, method=key, parent=i+offset, task=i%4+1,
                complete=int(kept.sum()), served_sum=actual.sum(),
                tracking=actual.mean() if kept.all() else NA,
                first=rms(one[sl]-ref[sl]).mean(), ideal=rms(ideal[sl]-ref[sl]).mean(),
                peak=1000*np.abs(timed[sl]-ref[sl]).max(-1).mean() if kept.all() else NA,
                attempted=int(valid[sl].sum()), fallback=int((status[sl]==1).sum()),
                failures=int((status[sl]==2).sum()),
                switched=int(((status[sl]==1)&(fields["raw"][sl]!=fields["chosen"][sl])).sum())))
        for phase in ("first", "later", "all"):
            take = (np.arange(12)==0 if phase=="first" else
                    np.arange(12)>0 if phase=="later" else np.ones(12,bool))
            sub = valid & take
            ts.append(dict(panel=mode, method=key, phase=phase, allowed_ms=cfg["limits_ms"][m],
                           planned=int(n*take.sum()), attempted=int(sub.sum()),
                           primary=int((status[sub]==0).sum()), fallback=int((status[sub]==1).sum()),
                           failures=int((status[sub]==2).sum()), late=int((timing[sub]>1.).sum()),
                           over_service=int(((service>budget)&sub).sum()),
                           consecutive=max(longest(row[take]>0) for row in status),
                           **quantiles(service[sub], "compute"), **quantiles(timing[sub],"last"),
                           **quantiles(fields["adjust_ns"][sub]/1.e6,"adjust")))
    print("PASS", mode, n, "histories,", len(ps)*8, "timed and ideal trajectories", flush=True)
    return ps, ts, dict(manifest=cfg, choices=lock), counts(plant,n)


def stats(ps):
    blocks = {}
    for row in ps:
        blocks.setdefault((row["panel"], row["method"]),[]).append(row)
    report, pairs, weight = [], [], {}
    rng = np.random.default_rng(111217)
    for (panel, method), group in blocks.items():
        offset = 0 if panel=="repeat" else 512
        assert all(int(row["parent"])==offset+i and int(row["task"])==1+i%4
                   for i,row in enumerate(group))
        for task in range(5):
            ids = [i for i in range(len(group)) if not task or task == 1+i%4]
            n = len(ids)
            if n not in weight:
                draw = rng.integers(n,size=(10000,n))
                weight[n] = np.stack([np.bincount(x,minlength=n) for x in draw])/n
            def values(key, block=group):
                return np.array([float(block[i][key]) if block[i][key]!=NA else np.nan for i in ids])
            def total(key):
                return int(values(key).sum())
            valid = total("complete")
            assert valid+total("failures") == n*8
            report.append(dict(panel=panel, task=task, method=method, parents=n, histories=n*8,
                complete=valid, ideal=values("ideal").mean(), first=values("first").mean(),
                tracking=values("tracking").mean() if valid==n*8 else NA,
                peak=values("peak").mean() if valid==n*8 else NA,
                when_complete=values("served_sum").sum()/valid if valid else NA,
                attempted=total("attempted"), fallback=total("fallback"), failures=total("failures"),
                switched=total("switched")))
            against = {"fast","dense2"} if panel=="sharing" else {
                "G0","prior","weight","joint","prior49","weight49"}
            for other in sorted(against-{method}):
                for key in ("tracking","ideal","first"):
                    d = values(key)-values(key,blocks[panel,other])
                    if np.isfinite(d).all():
                        lo, hi = np.quantile(weight[n]@d,[.025,.975])
                        avg = d.mean()
                        better, worse = int((d < -1.e-7).sum()),int((d>1.e-7).sum())
                        # Bound sensitivity to deleting any single parent.
                        if n > 1:
                            loo = (d.sum()-d)/(n-1)
                            low, high = loo.min(), loo.max()
                        else:
                            low = high = NA
                    else:
                        avg=lo=hi=better=worse=low=high=NA
                    pairs.append(dict(panel=panel, task=task, method=method, reference=other,
                                      metric=key, parents=n, delta=avg, lo=lo, hi=hi,
                                      better=better, worse=worse, leave1_low=low, leave1_high=high))
    return report,pairs


def build(args):
    args.out.mkdir(exist_ok=True, parents=True)
    all_rows, all_times, all_work, receipts = [], [], [], {}
    for run in args.runs:
        ps, ts, info, work = evidence(run, args.q_done, args.fixed)
        key = info["manifest"]["mode"]
        if key in receipts:
            raise ValueError("duplicate panel")
        receipts[key]=info
        all_rows.extend(ps)
        all_times.extend(ts)
        all_work.extend(dict(panel=key,**r) for r in work)
    report,pairs = stats(all_rows)
    files = {}
    for k,rows in (("parents",all_rows),("timing",all_times),("work",all_work),
                   ("summary",report),("pairs",pairs)):
        payload = csv_bytes(rows)
        files[k] = digest(payload)
        atomic(args.out/(OUT+k+".csv"),payload)
    atomic(args.out/(OUT+"receipt.json"),encode(dict(results=files, runs=receipts)))


def check(folder):
    meta = json.loads((folder/(OUT+"receipt.json")).read_bytes())
    def read(key):
        path = folder / (OUT+key+".csv")
        assert digest(path.read_bytes().replace(b"\r\n",b"\n")) == meta["results"][key]
        with path.open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    ps, times, work = read("parents"), read("timing"), read("work")
    report,pairs = stats(ps)
    for key, rows in (("summary",report), ("pairs",pairs)):
        values = read(key)
        assert len(rows)==len(values)
        for a,b in zip(rows,values):
            for k,v in a.items():
                if isinstance(v,str):
                    assert b[k] == v
                elif not np.isclose(float(b[k]),v,atol=1.e-8,rtol=1.e-8):
                    raise ValueError((k,v,b[k]))
    for t in times:
        assert int(t["attempted"])==sum(int(t[k]) for k in ("primary","fallback","failures"))
        for field in ("compute","last","adjust"):
            q = [float(t[field+"_"+k]) for k in ("p50","p95","p99","p999","max")]
            assert min(q)>=0. and q==sorted(q)
        if t["phase"]=="all":
            row = next(r for r in report if r["panel"]==t["panel"] and r["method"]==t["method"]
                       and r["task"]==0)
            for k in ("attempted","fallback","failures"):
                assert row[k]==int(t[k])
    for r in work:
        assert int(r["ticks"])==12*int(r["histories"])
        np.testing.assert_allclose(1.-int(r["compact_steps"])/int(r["dense_steps"]), float(r["saving"]))
    print("PASS",len(ps),"parent rows",len(pairs),"paired comparisons",len(times),"timing rows")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q-done", type=Path)
    cli.add_argument("--fixed", type=Path)
    cli.add_argument("--runs", type=Path, nargs="+")
    cli.add_argument("--out", type=Path)
    args=cli.parse_args()
    if args.runs:
        if args.out is None:
            cli.error("specify --out")
        build(args)
    else:
        check(ROOT/"results")
