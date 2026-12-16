"""AS-P08D: 200 ms development forecasts on public teleoperation records.

Use the external NeuralActuator directory, with train and validation CSVs only.
No hardware code, pretrained model, or upstream Python is loaded.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re

import numpy as np
import yaml


OUT = Path(__file__).resolve().parents[1] / "results"
H = np.arange(1, 11) / 50  # seconds
FILES = {
    "omx": ("configs/weight_all.yaml", 4, "current",
            "dad1250bf02ab1433f701858df6ef20c0fd1518101740dbf5a69fedd9f52f87d"),
    "so101": ("configs/so101_extended.yaml", 5, "load",
              "757e0db7b45ac0b3dba01938e26ff6dbda77833a391df9b4b2e1f61fa04d62f7"),
}
# Base = 8 joint and target increments. A = posture, E = tracking error, D = drive history.
# Empty and partial subsets are follow-up diagnostics on the same validation files.
FEATURES = {
    "ae": ("ridge9", "ridge9_g"), "aed": ("ridge9_d", "ridge9_dg"),
    "": ("diff", "diff_g"), "a": ("diff_a", "diff_a_g"), "e": ("diff_e", "diff_e_g"),
    "d": ("diff_d", "diff_d_g"), "ad": ("diff_ad", "diff_ad_g"),
    "ed": ("diff_ed", "diff_ed_g"),
}
CONDITIONAL = {"goal_delta"} | {v[1] for v in FEATURES.values()}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def paths(src, arm):
    cfg, _, _, digest = FILES[arm]
    spec = yaml.safe_load((src / cfg).read_text(encoding="utf-8"))
    if arm == "omx":
        files = spec["datasets"] + spec["val_datasets"]
    else:
        files = [p.relative_to(src).as_posix() for task in spec["task_dirs"]
                 for part in ("train", "validation") for p in (src / task / part).glob("*.csv")]
    require(all(Path(f).parts[-2] in ("train", "validation") for f in files), "split")
    hashes = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in sorted([cfg] + files)}
    require(len(set(hashes.values())) == len(files) + 1, "duplicate content")
    index = "".join(f"{f} {h}\n" for f, h in hashes.items())
    require(hashlib.sha256(index.encode()).hexdigest() == digest, "unexpected release")
    return sorted(files)


def history(t, q, g, drive, cuts):
    """Only timestamp and measured rows at or before each cut."""
    ix = cuts[:, None] + np.arange(-8, 1)
    speed = (q[cuts] - q[cuts - 4]) / (t[cuts] - t[cuts - 4])[:, None]
    x1 = np.column_stack((q[cuts], g[cuts] - q[cuts]))
    x9 = np.column_stack((x1, np.diff(q[ix], axis=1).reshape(len(ix), -1),
                          np.diff(g[ix], axis=1).reshape(len(ix), -1)))
    x9d = np.column_stack((x9, drive[ix].reshape(len(ix), -1)))
    return x1, x9, x9d, speed


def goal_prefix(t, g, cuts):
    """Separate hindsight-only input. ZOH goals on t + [0,20,...,180] ms."""
    grid = t[cuts, None] + np.r_[0, H[:-1]]
    idx = np.searchsorted(t, grid, side="right") - 1
    require(np.all(t[idx] <= grid) and np.array_equal(idx[:, 0], cuts), "future goal")
    return g[idx] - g[cuts, None]


def snippets(x):
    """Exact equality of all nine consecutive rows, not just scored origins."""
    ix = np.arange(len(x) - 8)[:, None] + np.arange(9)
    return {hashlib.sha256(a.tobytes()).digest() for a in x[ix]}


def load_file(src, file, arm):
    _, joints, channel, _ = FILES[arm]
    names = ["timestamp"] + [f"{col}{j}" for col in ["pos", "goal_pos", channel]
                             for j in range(1, joints + 1)]
    with (src / file).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        header = [k.strip() for k in next(rows)]
        idx = [header.index(k) for k in names]
        data = np.array([[float(row[j]) for j in idx] for row in rows])
    t = data[:, 0]
    q, g, drive = np.split(data[:, 1:], 3, axis=1)
    require(np.isfinite(data).all() and np.all(np.diff(t) > 0), file)
    # Disjoint forecast intervals. Histories may intersect preceding labels in the same file.
    cuts = []
    i = 8
    while t[i] + H[-1] <= t[-1]:
        cuts.append(i)
        i = np.searchsorted(t, t[i] + H[-1])
    cuts = np.array(cuts)
    require(np.all(t[cuts[1:]] >= t[cuts[:-1]] + H[-1]), "overlap")
    x1, x9, x9d, speed = history(t, q, g, drive, cuts)
    plan = goal_prefix(t, g, cuts)
    # Label interpolation is isolated from both history and retrospective goal features.
    grid = t[cuts, None] + H
    y = np.stack([np.interp(grid, t, col) for col in q.T], axis=2) - q[cuts, None]
    # A history must be bit-identical when all future rows are physically removed.
    for j, cut in enumerate(cuts):
        hist = history(t[:cut+1], q[:cut+1], g[:cut+1], drive[:cut+1], cuts[j:j+1])
        for got, want in zip(hist, (x1, x9, x9d, speed)):
            np.testing.assert_array_equal(got[0], want[j])
    mass = re.search(r"(\d+)g/", file)
    return dict(file=file, train="/train/" in file, motion="pick" if "pick" in file else "lift",
                grams=int(mass.group(1)) if mass else 0, rows=len(t), ms=1e3*np.diff(t),
                qg=snippets(np.column_stack((q, g))), goals=snippets(g),
                x1=x1, x9=x9, x9d=x9d, speed=speed, plan=plan, y=y)


def join(group, *, labels=False):
    keys = ["x1", "x9", "x9d", "speed", "plan"]
    if labels:
        require(all(r["train"] for r in group), "validation labels in training")
        keys.append("y")
    return {k: np.concatenate([row[k] for row in group]) for k in keys}


def ridge(x, y, z):
    """Fit mean squared error + 1e-3 times squared standardized coefficients."""
    avg, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1.0
    a, b = (x - avg) / scale, (z - avg) / scale
    mean = y.mean(0)
    w = np.linalg.solve(a.T @ a + len(x)*1e-3*np.eye(x.shape[1]), a.T @ (y - mean))
    return b @ w + mean


def design(batch, flags):
    d = batch["speed"].shape[1]
    x = batch["x9"]
    parts = []
    if "a" in flags:
        parts.append(x[:, :d])
    if "e" in flags:
        parts.append(x[:, d:2*d])
    parts.append(x[:, 2*d:])
    if "d" in flags:
        parts.append(batch["x9d"][:, x.shape[1]:])
    return np.column_stack(parts)


def forecasts(train, val):
    """Direct multi-horizon regression. Goal prefixes stop one grid step before each label."""
    n, d = len(val["x1"]), val["speed"].shape[1]
    shape = (n, len(H), d)
    out = dict(hold=np.zeros(shape), velocity=val["speed"][:, None]*H[None, :, None],
               goal_delta=val["plan"])
    y = train["y"]
    out["ridge1"] = ridge(train["x1"], y.reshape(len(y), -1), val["x1"]).reshape(shape)
    for flags, (strict, model) in FEATURES.items():
        xt, xv = design(train, flags), design(val, flags)
        out[strict] = ridge(xt, y.reshape(len(y), -1), xv).reshape(shape)
        pred, held = [], []
        for h in range(len(H)):
            a, b = [np.column_stack((x, m["plan"][:, 1:h+1].reshape(len(x), -1)))
                    for x, m in ((xt, train), (xv, val))]
            zero = np.column_stack((xv, np.zeros((n, h*d))))
            p, r = np.split(ridge(a, y[:, h], np.vstack((b, zero))), 2)
            pred.append(p)
            held.append(r)
        out[model] = np.stack(pred, axis=1)
        if flags == "aed":
            out["ridge9_dg_hold"] = np.stack(held, axis=1)
        np.testing.assert_allclose(pred[0], out[strict][:, 0], rtol=0, atol=1e-10)
    return out


def sensitivity(arm, split, fit, test, pred):
    """Re-solve two history models using an SVD and training-only effective degrees of freedom."""
    val = join(test)
    y = fit["y"].reshape(len(fit["y"]), -1)
    bounds = np.cumsum([len(v["y"]) for v in test])[:-1]
    target_df = None
    for flags in ("", "aed"):
        model = FEATURES[flags][0]
        x, z = design(fit, flags), design(val, flags)
        scale = x.std(0)
        scale[scale < 1e-10] = 1
        u, s, vt = np.linalg.svd((x - x.mean(0))/scale, full_matrices=False)
        a, b = ((z - x.mean(0))/scale) @ vt.T, u.T @ (y - y.mean(0))

        def degrees(lam):
            return np.sum(s**2/(s**2 + lam*len(x)))

        penalties = [(str(lam), lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1)]
        if not flags:
            target_df = degrees(1e-3)
        else:
            lo, hi = 0, 100
            for _ in range(60):
                mid = (lo + hi)/2
                if degrees(mid) > target_df:
                    lo = mid
                else:
                    hi = mid
            require(abs(degrees(mid) - target_df) < 1e-8, "degrees of freedom")
            penalties.append(("match_diff_df", mid))
        for label, lam in penalties:
            p = (a * (s/(s**2 + lam*len(x)))) @ b + y.mean(0)
            if lam == 1e-3:
                np.testing.assert_allclose(p.reshape(pred[model].shape), pred[model],
                                           rtol=0, atol=1e-10)
            rms = [1e3*np.sqrt(np.mean((block.reshape(v["y"].shape) - v["y"])**2))
                   for block, v in zip(np.split(p, bounds), test, strict=True)]
            yield dict(arm=arm, split=split, motion=test[0]["motion"], val_files=len(test),
                       model=model, mode=label, penalty=lam, df=degrees(lam), rmse_mrad=np.mean(rms))


def partitions(train, val):
    for split in ("within", "grams", "motion"):
        for group in sorted({v.get(split) for v in val}):
            fit = [r for r in train if split == "within" or r[split] != group]
            test = [v for v in val if v.get(split) == group]
            yield split, fit, test

    # Follow-up control. Equalize training mass mix, file count and cut count.
    # Recording indices balance counts only. Two recordings do not share a physical state.
    by_motion = {m: {(r["grams"], Path(r["file"]).name): r for r in train if r["motion"] == m}
                 for m in ("pick", "lift")}
    common = sorted(set.intersection(*(set(s) for s in by_motion.values())))
    matched = {"pick": [], "lift": []}
    for key in common:
        size = min(len(s[key]["y"]) for s in by_motion.values())
        for m, files in by_motion.items():
            r = files[key]
            sampled = np.linspace(0, len(r["y"]) - 1, size, dtype=int)
            matched[m].append({k: r[k][sampled] for k in ("x1", "x9", "x9d", "speed", "plan", "y")}
                              | {"train": True})
    for m, other in [("pick", "lift"), ("lift", "pick")]:
        test = [v for v in val if v["motion"] == m and v["grams"] in {k[0] for k in common}]
        yield "matched_same", matched[m], test
        yield "matched_cross", matched[other], test


def evaluate(arm, dataset):
    train = [v for v in dataset if v["train"]]
    val = [v for v in dataset if not v["train"]]
    train_qg = set.union(*(v["qg"] for v in train))
    train_goals = set.union(*(v["goals"] for v in train))
    audit, scores, regularization = [], [], []
    for v in val:
        cell = [a for a in train if (a["motion"], a["grams"]) == (v["motion"], v["grams"])]
        require(len(cell) == 8, "task coverage")
        audit.append(dict(arm=arm, file=v["file"], train_same_task=len(cell), rows=v["rows"],
                          cuts=len(v["y"]), dt_med_ms=np.median(v["ms"]), dt_max_ms=max(v["ms"]),
                          unique_qg9=len(v["qg"]), shared_qg9=len(v["qg"] & train_qg),
                          unique_g9=len(v["goals"]), shared_g9=len(v["goals"] & train_goals),
                          goal_changed_cuts=np.any(v["plan"] != 0, axis=(1, 2)).sum()))
    for split, fit, test in partitions(train, val):
        x = join(fit, labels=True)
        val_inputs = join(test)
        pred = forecasts(x, val_inputs)
        if split == "within":
            # Ignore arbitrary changes to future targets under the history-only protocol.
            flipped = forecasts(x, val_inputs | {"plan": -val_inputs["plan"]})
            for model in pred.keys() - CONDITIONAL:
                np.testing.assert_array_equal(pred[model], flipped[model])
        if split.startswith("matched"):
            regularization.extend(sensitivity(arm, split, x, test, pred))
        start = 0
        for v in test:
            n = len(v["y"])
            for model, p in pred.items():
                err = 1000*(p[start:start+n] - v["y"])
                se = np.mean(err**2, axis=(1, 2))
                scores.append(dict(arm=arm, split=split, motion=v["motion"], grams=v["grams"],
                                   fit_files=len(fit), fit_cuts=len(x["y"]), val_cuts=n,
                                   input="recorded_goal" if model in CONDITIONAL else "history",
                                   model=model, rmse_mrad=np.sqrt(se.mean()),
                                   endpoint_mrad=np.sqrt(np.mean(err[:, -1]**2)),
                                   window_p95_mrad=np.percentile(np.sqrt(se), 95)))
            start += n
    return audit, scores, regularization


def summarize(scores):
    groups = {}
    for row in scores:
        key = (row["arm"], row["split"], row["input"], row["model"])
        groups.setdefault(key, []).append(row)
    for (arm, split, inputs, model), rows in groups.items():
        means = {k: np.mean([r[k] for r in rows])
                 for k in ("rmse_mrad", "endpoint_mrad", "window_p95_mrad")}
        yield dict(arm=arm, split=split, input=inputs, model=model, val_files=len(rows),
                   val_cuts=sum(r["val_cuts"] for r in rows), **means)


def save(name, rows, write):
    path = OUT / f"p08_public_{name}.csv"
    keys = list(rows[0])
    if write:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == keys, "table format")
        for row, ref in zip(rows, reader, strict=True):
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    np.testing.assert_allclose(v, float(ref[k]), rtol=0, atol=1e-6, equal_nan=False)
                else:
                    require(str(v) == ref[k], f"{name}: {k}")
    print(path.name, len(rows), "rows verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="External NeuralActuator directory")
    parser.add_argument("--write", action="store_true", help="Rebuild derived tables")
    args = parser.parse_args()
    audit, scores, regularization = [], [], []
    for arm in FILES:
        records = [load_file(args.source, f, arm) for f in paths(args.source, arm)]
        print(arm, len(records), "files", sum(v["rows"] for v in records), "rows",
              sum(len(v["y"]) for v in records), "cuts pass truncation")
        checks, rows, reg = evaluate(arm, records)
        audit.extend(checks)
        scores.extend(rows)
        regularization.extend(reg)
    require(len(audit) == 19 and len(scores) == (19*3 + 18*2)*21, "incomplete evaluation")
    save("audit", audit, args.write)
    save("scores", scores, args.write)
    save("summary", list(summarize(scores)), args.write)
    save("ridge", regularization, args.write)


if __name__ == "__main__":
    main()
