"""Freeze-check, independently replay and score AS-P12C. Public mode needs NumPy."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from study import atomic, csv_bytes, digest, encode, longest

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "p12_control_"
NA = "NA"


def raw(run):
    source = (run/"manifest.json").read_bytes()
    lock = json.loads((run/"prediction.lock.json").read_bytes())
    cfg = json.loads(source)
    assert lock["config"] == digest(source) and lock["status"] == "frozen"
    assert lock["exit"] == 0 and not cfg["calibration"] and not cfg["hardware"]
    blocks = []
    for i, expected in enumerate(lock["outputs"]):
        path = run/f"block_{i*32:04d}.npz"
        assert digest(path.read_bytes()) == expected
        assert json.loads(path.with_suffix(".done").read_bytes()) == dict(
            config=lock["config"], output=expected, exit=0, offset=i*32)
        with np.load(path, allow_pickle=False) as f:
            blocks.append({k: f[k] for k in f.files})
    assert len(blocks)*4 == cfg["parents"]
    return cfg, {k: np.concatenate([v[k] for v in blocks], axis=1) for k in blocks[0]}, digest(encode(lock))


def rms(x):
    return 1000*np.sqrt(np.mean(x**2, axis=-1))


def independent(plant, chosen, expected):
    """Replay selected targets from hidden cut again, without any online model."""
    from p11_family import simulate

    n = len(chosen)
    z, p = plant["cut"][:n], plant["params"][:n]
    alive = np.ones(n, dtype=bool)
    rows = np.arange(n)
    for k, t in enumerate(range(0, 200, 17)):
        j = chosen[:, k]
        alive &= (j >= 0) & (j < 7)
        j = np.where(alive, j, 0).astype(int)
        u = plant["plan"][rows, j, t:t+17]
        g = plant["gain"][rows, j]
        y, end, _ = simulate(z, p, u[:, None], g[:, None])
        z = end[:, 0]
        np.testing.assert_array_equal(y[alive, 0], expected[alive, t:t+17])
        assert np.isnan(expected[~alive, t:t+17]).all()
    return alive


def quantiles(x, tag):
    levels = np.quantile(x, [.5, .95, .99, .999, 1.])
    return {tag+"_"+name: v for name, v in zip(("p50", "p95", "p99", "p999", "max"), levels)}


def audit(run, plant, validation_sha, step_sha):
    cfg, arrays, receipt = raw(run)
    assert cfg["input"] == validation_sha and cfg["code"]["p11_step.cpp"] == step_sha
    n = cfg["parents"]*8
    t = np.arange(0, 200, 17)
    assert n in (32, 1024)
    parent, timing = [], []
    for m, name in enumerate(cfg["methods"]):
        record = arrays["trace"][m]
        info = {k: record[:, :, j] for j, k in enumerate(cfg["fields"])}
        status = info["status"]
        valid = np.isfinite(status)
        assert np.all((status[valid] >= 0) & (status[valid] <= 2))
        service = sum(info[f+"_ns"] for f in ("fit", "base", "extra", "adjust")) / 1e6
        allowance = np.where(t == 0, 18., float(cfg["budget_ms"]))
        regular = (info["full_ready_ns"] <= 0) & (service <= allowance)
        backup = (info["base_ready_ns"] <= 0) & ((info["fit_ns"]+info["base_ns"])*1e-6 <= allowance)
        np.testing.assert_array_equal(status[valid], np.where(regular, 0, np.where(backup, 1, 2))[valid])
        assert np.isfinite(record[valid]).all()
        assert np.allclose(sum(info[f"w{k}"] for k in range(4))[valid], 1.)
        assert all(np.abs(info[f"b{k}"][valid]).max() <= 8.+1.e-12 for k in range(4))
        actual = arrays["truth"][m]
        ideal = arrays["ideal"][m]
        complete = independent(plant, info["chosen"], actual)
        assert independent(plant, arrays["actions"][m], ideal).all()
        assert valid[:, 0].all() and np.array_equal(valid[:, 1:], status[:, :-1] < 2)
        np.testing.assert_array_equal(~complete, (status==2).any(1))
        first = arrays["actions"][m, :, 0]
        once = plant["labels"][np.arange(n), first]
        target = plant["ref"][:n]
        for k in range(cfg["parents"]):
            sl = slice(8*k, 8*k+8)
            group = complete[sl]
            served = rms(actual[sl][group]-target[sl][group])
            total = served.sum()
            parent.append(dict(profile=cfg["mode"], method=name, parent=k+512, task=k%4+1,
                histories=8, complete=int(group.sum()), tracking=total/8 if group.all() else NA,
                served_sum=total, ideal=rms(ideal[sl]-target[sl]).mean(),
                first=rms(once[sl]-target[sl]).mean(),
                peak=1000*np.max(abs(actual[sl]-target[sl]),axis=1).mean() if group.all() else NA,
                backup=int((status[sl]==1).sum()), failed=int((status[sl]==2).sum()),
                issued=int((status[sl]<2).sum()), truncated=int((~valid[sl]).sum()),
                first_switch=int((first[sl] != 0).sum()),
                changed=int(((status[sl]==1) & (info["chosen"][sl]!=info["raw"][sl])).sum())))
        for phase in ("first", "later", "all"):
            period = t == 0 if phase == "first" else t != 0 if phase == "later" else t >= 0
            mask = valid & period
            assert mask.any()
            staged = info["last_ns"][mask]/1e6
            timing.append(dict(profile=cfg["mode"], method=name, phase=phase, histories=n,
                               expected=n*int(period.sum()), attempted=int(mask.sum()),
                               timely=int((status[mask]==0).sum()), backup=int((status[mask]==1).sum()),
                               failed=int((status[mask]==2).sum()),
                               late=int((staged>1.).sum()), service_over17=int((service[mask]>17).sum()),
                               cap_over=int((service>allowance)[mask].sum()),
                               consecutive=max(longest(row[period]>0) for row in status),
                               max_backlog_ms=np.maximum(0., staged-info["adjust_ns"][mask]/1.e6).max(),
                               **quantiles(service[mask], "compute"), **quantiles(staged, "last"),
                               **quantiles(info["adjust_ns"][mask]/1.e6, "update")))
    print("PASS", cfg["mode"], cfg["parents"], "parents", len(parent)*8,
          "timed trajectories and ideal counterparts", flush=True)
    return parent, timing, dict(config=cfg, receipt=receipt)


def references(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for key in ("G0", "bank4", "fork", "transformer"):
        y = [float(r["rolling"]) for r in rows if r["method"] == key]
        expected = 3 if key in ("fork", "transformer") else 1
        table["P11_"+key] = np.array(y).reshape(expected, 128).mean(0)
    return table


def summaries(rows, reference):
    report, pairs = [], []
    groups = {}
    for r in rows:
        groups.setdefault((r["profile"], r["method"]), []).append(r)
    rng = np.random.default_rng(111217)
    resampling = {}
    for (profile, name), block in groups.items():
        assert all(int(r["parent"]) == i+512 and int(r["task"]) == i%4+1 for i,r in enumerate(block))
        for task in range(5):
            sel = [i for i in range(len(block)) if not task or i%4+1 == task]
            n = len(sel)
            if n not in resampling:
                draws = rng.integers(n, size=(10000, n))
                resampling[n] = np.stack([np.bincount(a, minlength=n) for a in draws])/n
            def a(k, data=block):
                return np.array([float(data[i][k]) if data[i][k]!=NA else np.nan for i in sel])
            def total(k):
                return int(a(k).sum())
            def mean(k):
                v = a(k)
                return v.mean() if np.isfinite(v).all() else NA
            done = total("complete")
            assert total("histories") == n*8
            assert done+total("failed") == n*8
            assert total("issued")+total("failed")+total("truncated") == n*8*12
            report.append(dict(profile=profile, method=name, task=task,
                               parents=n, histories=n*8, complete=done, first=mean("first"),
                               ideal=mean("ideal"), tracking=mean("tracking"), peak=mean("peak"),
                               when_complete=a("served_sum").sum()/done if done else NA,
                               issued=total("issued"), backup=total("backup"),
                               failed=total("failed"), truncated=total("truncated"),
                               effective_fallback=total("changed")))
            keys = {"G0", "prior", "joint", "P11_G0", "P11_bank4", "P11_fork", "P11_transformer"}
            if name in ("joint", "weight", "bias"):
                keys |= {"weight","equal","bias","held"}
            if name.endswith("49"):
                keys |= {"prior49","weight49",name[:-2]}
            for key in sorted(keys-{name}):
                if key not in reference and (profile,key) not in groups:
                    continue
                metrics = ("tracking","ideal") if key in reference else ("tracking","ideal","first")
                for metric in metrics:
                    left = a(metric)
                    right = reference[key][sel] if key in reference else a(metric, groups[profile,key])
                    d = left-right
                    if np.isfinite(d).all():
                        avg = d.mean()
                        lo, hi = np.quantile(resampling[n]@d, [.025, .975])
                        better, worse = int((d < -1.e-7).sum()), int((d > 1.e-7).sum())
                    else:
                        avg = lo = hi = better = worse = NA
                    pairs.append(dict(profile=profile, task=task, method=name, reference=key,
                                      metric=metric, parents=n, delta=avg, lo=lo, hi=hi,
                                      better=better, worse=worse))
    return report, pairs


def build(out, runs):
    sys.path.insert(0, str(ROOT/"tools"))
    import p11_family as sim
    from p12_runtime import library
    out.mkdir(parents=True, exist_ok=True)
    lib = library(out)
    validation = sim.load("validation", private=True)
    parents, times, receipts = [], [], {}
    for run in runs:
        r, t, info = audit(run, validation, sim.digest(sim.WORK/"validation.npz"), sim.digest(sim.SRC))
        profile = info["config"]["mode"]
        if profile in receipts:
            raise ValueError("repeated timing profile")
        parents.extend(r)
        times.extend(t)
        receipts[profile] = info
    baseline = sim.ROOT/"results/p11_control_rolling20000_parents.csv"
    report, pairs = summaries(parents, references(baseline))
    files = {}
    for key, rows in (("summary",report), ("pairs",pairs), ("parents",parents), ("timing",times)):
        data = csv_bytes(rows)
        atomic(out/(PREFIX+key+".csv"), data)
        files[key]=digest(data)
    receipt = dict(runs=receipts, reference=digest(baseline.read_bytes()), outputs=files)
    atomic(out/(PREFIX+"receipt.json"), encode(receipt))


def validate(folder):
    receipt = json.loads((folder/(PREFIX+"receipt.json")).read_bytes())
    def read(k):
        p = folder/(PREFIX+k+".csv")
        assert digest(p.read_bytes().replace(b"\r\n", b"\n")) == receipt["outputs"][k]
        with p.open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    reference = folder/"p11_control_rolling20000_parents.csv"
    assert digest(reference.read_bytes().replace(b"\r\n", b"\n")) == receipt["reference"]
    parents = read("parents")
    report, pairs = summaries(parents, references(reference))
    for new, key in ((report,"summary"),(pairs,"pairs")):
        pub = read(key)
        assert len(pub)==len(new)
        for expected, actual in zip(new, pub):
            assert set(actual)==set(expected)
            for k, v in expected.items():
                if isinstance(v, str):
                    assert actual[k]==v
                elif not np.isclose(float(actual[k]), v, rtol=1.e-8, atol=1.e-8):
                    raise ValueError((key,k,v,actual[k]))
    times = read("timing")
    for r in times:
        assert int(r["attempted"]) == sum(int(r[k]) for k in ("timely","backup","failed"))
        for prefix in ("compute","last","update"):
            scale = [float(r[prefix+"_"+k]) for k in ("p50","p95","p99","p999","max")]
            assert np.isfinite(scale).all() and scale==sorted(scale) and min(scale)>=0.
        if r["phase"]=="all":
            ref = next(a for a in report if a["profile"]==r["profile"] and
                       a["method"]==r["method"] and a["task"]==0)
            assert int(r["failed"]) == ref["failed"] and int(r["backup"]) == ref["backup"]
            assert int(r["attempted"]) == ref["issued"]+ref["failed"]
    print("PASS", len(parents), "parent records", len(report), "control summaries",
          len(pairs), "paired rows and", len(times), "timing rows.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", nargs="+", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.runs:
        if args.out is None:
            cli.error("specify a separate output directory")
        build(args.out, args.runs)
    else:
        validate(ROOT/"results")
