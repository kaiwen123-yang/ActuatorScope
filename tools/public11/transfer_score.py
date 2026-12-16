"""Matched-history ridge readouts and grouped contrasts for AS-P11PT."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .panel import ridge
from .records import require


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results"
PREFIX = "p11_real_transfer_"
SEEDS = (5101, 5102, 5103)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in r.items()})
    tmp.replace(path)


def design(rx):
    """Only scalar-axis histories. rx is [window, joint, time, channel]."""
    # Endpoint-inclusive knots 0, 15, ..., 119 ms relative to the history start.
    knots = np.rint(np.linspace(0, 119, 9)).astype(int)
    n, d = rx.shape[:2]
    duq = np.diff(rx[:, :, knots, :2].astype(float), axis=2)
    diff = duq.reshape(n, d, 16)
    # Five 20 ms lags for a recursively updated ARX with the goal held.
    z = rx[:, :, 19::20, :2].astype(float)
    steps = np.diff(z, axis=2)
    error = z[:, :, -1, :1]-z[:, :, -1, 1:2]
    arx = np.concatenate((steps[..., 0], steps[..., 1], error), axis=2)
    duration = .060 + rx[:, :, -61, 3].astype(float) - rx[:, :, -1, 3]
    require((duration > 0).all(), "missing slope support")
    cv = -rx[:, :, -61, 1].astype(float)/duration
    return diff, arx, cv[..., None]*np.arange(20, 201, 20)


def arx_predict(x, y, z):
    # Convert labels back to rad before feeding a prediction into the history.
    a = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-9] = 1
    train = (x-a)/scale
    target = y[:, 0]*.001
    bias = target.mean()
    w = np.linalg.solve(train.T@train+len(x)*.001*np.eye(x.shape[1]), train.T@(target-bias))
    result = []
    for _ in range(10):
        dq = ((z-a)/scale)@w + bias
        result.append(dq)
        z = np.column_stack((z[:, 1:5], np.zeros(len(z)), z[:, 6:10], dq, z[:, 10]-dq))
    return np.cumsum(result, axis=0).T*1000


def axis_prediction(x, y, fit, val, func=ridge):
    """One independently fitted ten-output head per axis. No joint pooling."""
    return np.stack([func(x[fit, j], y[fit, j], x[val, j]) for j in range(x.shape[1])], axis=1)


def folds(name, manifest):
    roles = defaultdict(lambda: defaultdict(list))
    for r in read_csv(TABLES/"p11_public_splits.csv"):
        if r["dataset"] == name:
            roles[r["split"]][r["role"]].append(r["record"])
    for split, s in roles.items():
        sets = [set(s[k]) for k in ("train", "evaluate")]
        require(not sets[0].intersection(sets[1]), "split leakage")
        def ix(which):
            return np.concatenate([np.arange(*manifest["ids"][k]) for k in s[which]])
        yield split, s, ix("train"), ix("evaluate")


def cluster(dataset, row):
    meta = json.loads(row["meta"])
    if dataset == "kr300":
        return meta["parent"]
    if dataset in ("xl330", "sts"):
        return str((meta["mass"], meta["length"]))
    return row["record"]


def add_contrasts(rows):
    """Descriptive resampling, conditional on these instruments and tasks."""
    groups = sorted(set(r["cluster"] for r in rows))
    index = np.array([groups.index(r["cluster"]) for r in rows])
    counts = np.bincount(index)
    n = len(groups)
    bootstrap = np.random.default_rng(111217).integers(n, size=(10000, n))
    def average(model):
        if model in rows[0]:
            return np.array([r[model] for r in rows])
        return np.array([[r[f"{model}_{s}"] for s in SEEDS] for r in rows]).mean(1)
    for a, b in (
        ("fork_best_plus", "diff"), ("fork_best_plus", "arx"), ("fork_best_plus", "direct_arx"),
        ("fork_best_plus", "fork_random_plus"), ("fork_best_plus", "fork_last_plus"),
        ("fork_best_plus", "transformer_best_plus"), ("fork_best_plus", "gru_best_plus"),
        ("fork_best_only", "fork_random_only"), ("fork_best_only", "fork_last_only"),
        ("fork_best_only", "transformer_best_only"), ("fork_best_only", "gru_best_only"),
        ("transformer_best_plus", "transformer_random_plus"), ("gru_best_plus", "gru_random_plus")
    ):
        x, y = average(a), average(b)
        difference = x-y
        totals = np.bincount(index, weights=difference)
        sampled = totals[bootstrap].sum(1) / counts[bootstrap].sum(1)
        lo, hi = np.percentile(sampled, [2.5, 97.5])
        yield dict(dataset=rows[0]["dataset"], split=rows[0]["split"], left=a, right=b,
                   files=len(rows), clusters=n, cuts=sum(r["cuts"] for r in rows),
                   left_mrad=x.mean(), right_mrad=y.mean(), diff_mrad=difference.mean(),
                   lower_mrad=lo, upper_mrad=hi, wins=int((difference < 0).sum()),
                   tied=int((difference == 0).sum()), losses=int((difference > 0).sum()))


def score(name, work):
    from .transfer import VARIANTS, STAGES, read, verified
    folder = work / name
    source = {r["record"]: r for r in read_csv(TABLES/"p11_public_inputs.csv") if r["dataset"] == name}
    manifest = read(folder/"input.done")
    require(verified(folder, manifest), "corrupt source " + name)
    rx = np.load(folder/"rx.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(folder/"y.npy", mmap_mode="r", allow_pickle=False)
    require(rx.shape[:2] == y.shape[:2] and y.shape[2] == 10, "label count")
    diff, arx, cv = design(rx)
    features, runs = {}, []
    for variant in VARIANTS:
        for stage in STAGES:
            for seed in SEEDS:
                job = folder/f"{variant}-{stage}-{seed}"
                meta = read(job/"feature.done")
                deps = meta["deps"]
                require(verified(job, meta) and deps["inputs"] == manifest["files"]["rx.npy"] and
                        deps["source"] == manifest["deps"]["version"], "unverified inputs")
                z = np.load(job/"z.npy", mmap_mode="r", allow_pickle=False)
                require(z.shape == (len(y)*y.shape[1], 48), "embedding alignment")
                features[variant+"_"+stage, seed] = z.reshape(*y.shape[:2], 48)
                runs.append(dict(dataset=name, **deps["model"], files=len(manifest["ids"]),
                                 source_records=manifest["source_records"], cuts=len(y), axes=y.shape[1],
                                 min_events=manifest["min_events"], mean_events=manifest["mean_events"],
                                 input_sha256=deps["inputs"], target_sha256=manifest["files"]["y.npy"],
                                 feature_sha256=meta["files"]["z.npy"], code_config=deps["source"]))
    tables = dict(runs=runs, summary=[], files=[], axes=[], contrasts=[])
    for split, s, fit, val in folds(name, manifest):
        records = []
        for key in s["evaluate"]:
            a, b = manifest["ids"][key]
            records.append(dict(dataset=name, split=split, record=key, cluster=cluster(name, source[key]),
                                axes=y.shape[1], cuts=b-a))
        lengths = [r["cuts"] for r in records]
        ends = np.cumsum(lengths)[:-1]

        def add(model, seed, pred):
            require(pred.shape == y[val].shape and np.isfinite(pred).all(), "forecast failure")
            err = pred-y[val]
            sq = err*err
            axis = np.stack([part.mean((0, 2))**.5 for part in np.split(sq, ends)])
            rms = (np.mean(axis**2, axis=1))**.5
            end = [np.mean(part[:, :, -1])**.5 for part in np.split(sq, ends)]
            key = f"{model}_{seed}" if seed else model
            for r, v in zip(records, rms, strict=True):
                r[key] = v
            info = dict(dataset=name, split=split, model=model, seed=seed,
                        train_files=len(s["train"]), train_cuts=len(fit),
                        files=len(records), cuts=len(val), axes=y.shape[1])
            tables["summary"].append(dict(**info, rmse_mrad=rms.mean(), end_mrad=np.mean(end)))
            for j, value in enumerate(axis.mean(0), 1):
                tables["axes"].append(dict(**info, axis=j, rmse_mrad=value))

        add("hold", 0, np.zeros_like(y[val]))
        add("cv", 0, cv[val])
        add("diff", 0, axis_prediction(diff, y, fit, val))
        add("arx", 0, axis_prediction(arx, y, fit, val, func=arx_predict))
        add("direct_arx", 0, axis_prediction(arx, y, fit, val))
        for (tag, seed), z in features.items():
            # Same fixed ridge coefficient, train-only scaling and identical validation cuts.
            add(tag+"_only", seed, axis_prediction(z.astype(float), y, fit, val))
            add(tag+"_plus", seed, axis_prediction(np.concatenate((diff, z), axis=2), y, fit, val))
        tables["files"].extend(records)
        tables["contrasts"].extend(add_contrasts(records))
        print(name, split, len(fit), len(val), len(records), flush=True)
    return tables


def verify(out, full):
    files = read_csv(out / (PREFIX+"files.csv"))
    summary = read_csv(out / (PREFIX+"summary.csv"))
    runs = read_csv(out / (PREFIX+"runs.csv"))
    axes = read_csv(out / (PREFIX+"axes.csv"))
    contrasts = read_csv(out / (PREFIX+"contrasts.csv"))
    groups = defaultdict(list)
    for r in files:
        groups[r["dataset"], r["split"]].append(r)
    expected = defaultdict(set)
    for r in read_csv(TABLES/"p11_public_splits.csv"):
        if r["role"] == "evaluate" and r["dataset"] not in ("emps", "ced"):
            expected[r["dataset"], r["split"]].add(r["record"])
    if full:
        require(set(groups) == set(expected), "incomplete panel")
    for key, values in groups.items():
        require(set(v["record"] for v in values) == expected[key] and
                len(values) == len(expected[key]), "missing record")
    require(len(summary) == len(groups)*59 and len(contrasts) == len(groups)*13, "comparison count")
    require(len(runs) == len({d for d, _ in groups})*27, "cache count")
    require(len(axes) == sum(int(r["axes"]) for r in summary), "axis count")
    for r in summary:
        selected = groups[r["dataset"], r["split"]]
        method = r["model"]+("_"+r["seed"] if r["seed"] != "0" else "")
        values = np.array([float(s[method]) for s in selected])
        require(np.isfinite(values).all() and (values >= 0).all(), "rmse range")
        require(sum(int(s["cuts"]) for s in selected) == int(r["cuts"]), "cut count")
        np.testing.assert_allclose(values.mean(), float(r["rmse_mrad"]), rtol=1e-8)
    for row in contrasts:
        require(sum(int(row[k]) for k in ("wins", "tied", "losses")) == int(row["files"]), "pair count")
    actual = {(r["dataset"], r["split"], r["model"], r["seed"]): r for r in summary}
    require(len(actual) == len(summary), "duplicate result")
    axis_rows = defaultdict(list)
    for row in axes:
        axis_rows[row["dataset"], row["split"], row["model"], row["seed"]].append(int(row["axis"]))
    require(set(axis_rows) == set(actual), "axis keys")
    for key, values in axis_rows.items():
        require(sorted(values) == list(range(1, int(actual[key]["axes"])+1)), "missing axis")
    extra = out / (PREFIX+"sensitivity.csv")
    if extra.exists() or out == TABLES:
        checked = matched = 0
        rows = read_csv(extra)
        for row in rows:
            if row["rule"] == "match_diff":
                np.testing.assert_allclose(float(row["df_mean"]), float(row["df_diff_mean"]), atol=1e-8)
                matched += 1
            if row["rule"] == "default":
                method = row["model"].replace("-", "_")+"_plus" if row["seed"] != "0" else "diff"
                ref = actual[row["dataset"], row["split"], method, row["seed"]]
                np.testing.assert_allclose(float(row["rmse_mrad"]), float(ref["rmse_mrad"]), rtol=1e-8)
                checked += 1
        require(checked == matched == len(groups)*13 and len(rows) == 4*checked, "sensitivity count")
        print("PASS", len(rows), "penalty controls", checked, "shared forecasts")
    print("PASS", len(groups), "splits", len(runs), "caches", len(summary), "scores",
          len(axes), "axis scores", len(files), "file rows", len(contrasts), "paired rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--datasets", nargs="+")
    args = p.parse_args()
    if args.work:
        from .transfer import PANELS, save, digest
        if args.out is None:
            p.error("provide a separate --out")
        names = args.datasets or PANELS
        require(set(names) <= set(PANELS), "unsupported dataset")
        args.out.mkdir(parents=True, exist_ok=True)
        data = defaultdict(list)
        for name in names:
            for table, values in score(name, args.work).items():
                data[table].extend(values)
        for table, values in data.items():
            write(args.out / f"{PREFIX}{table}.csv", values)
        verify(args.out, not args.datasets)
        save(args.out / "score.done", dict(status="done", exit=0, source=digest(Path(__file__)),
                                           files={p.name:digest(p) for p in args.out.glob(PREFIX+"*.csv")}))
    else:
        verify(args.out or TABLES, not args.datasets)


if __name__ == "__main__":
    main()
