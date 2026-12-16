"""AS-P08EV. Score locked estimator forecasts on P08 at the initial cut only."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import p08_encoders as frozen
from p08_encoders import require


OUT = frozen.ROOT / "results"
FAMILIES = ("wide2", "full", "gru", "naid")
CELLS = ("base", "delay3", "kp80", "kp120", "limit80", "conditional", "combo")
METRICS = ("action", "position", "regret")
PAIRS = (("full", "wide2"), ("gru", "wide2"), ("naid", "wide2"),
         ("full", "gru"), ("full", "naid"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metadata():
    rows = read(OUT / "p08_source.csv") + read(OUT / "p08_challenge.csv")
    require(len(rows) == 896, "manifest length")
    for i, row in enumerate(rows):
        challenge = i >= 768
        parent = ("C08_" if challenge else "P08_") + f"{i%128//2 + 1:03d}"
        require(row["parent_id"] == parent and row["member"] == "AB"[i%2], "parent order")
        require(row["firmware"] == CELLS[i//128], "firmware order")
        require(int(row["local_column"]) == i + 1 - 768*challenge, "local column")
        require(row["split"] == ("challenge" if challenge else "development"), "split")
    return rows


def field(rows, key):
    file, var = ("inputs", "ref") if key == "reference" else ("labels", "q")
    parts = []
    for _, prefix, _ in frozen.PANELS:
        a = loadmat(frozen.BASE / f"{prefix}{file}.mat", variable_names=[var])[var].T
        parts.append(a)
    result = np.concatenate(parts)
    require(result.dtype == np.float32 and np.isfinite(result).all(), key)
    for r, a in zip(rows, result, strict=True):
        require(frozen.digest(a) == r[f"{key}_sha256"], f"{key} digest")
    return result.astype(float)


def rms(a):
    return np.sqrt(np.mean(np.square(a), axis=-1)) * 1000


def choices(qhat, ref):
    return rms(qhat - ref[:, None, :]).argmin(axis=1)


def preflight(rows):
    frozen.check_lock(*frozen.inputs())
    ref = field(rows, "reference")
    require(ref.shape == (896, 200), "reference")
    forecasts = {}
    stamp = sha256()
    for file in (frozen.LOCK, OUT/"p08_source.csv", OUT/"p08_challenge.csv",
                 Path(frozen.__file__), Path(__file__)):
        stamp.update(file.read_bytes().replace(b"\r\n", b"\n"))
    for model, seed, _ in frozen.model_ids():
        parts = []
        for split, _, n in frozen.PANELS:
            with np.load(frozen.CACHE / f"{split}_{model}_{seed}.npz", allow_pickle=False) as data:
                parts.append(data["qhat"])
        pred = np.concatenate(parts).astype(float)
        idx = choices(pred, ref)
        forecasts[model, seed] = pred, idx
        stamp.update(idx.astype("<i8").tobytes())
    print("Pre-score digest", stamp.hexdigest())
    return ref, forecasts, stamp.hexdigest()


def losses(pred, choice, truth, ref):
    error = pred - truth
    action = rms(error[:, 1:] - error[:, :1]).mean(1)
    position = rms(error).mean(1)
    cost = rms(truth - ref[:, None, :])
    regret = cost[np.arange(len(cost)), choice] - cost.min(1)
    out = np.column_stack((action, position, regret))
    require(np.isfinite(out).all() and (out >= 0).all(), "invalid error")
    return out


def groups():
    # Six interventions share the same 64 development parents. Combo uses 64 new parents.
    yield "development", "all", slice(0, 768)
    for i, cell in enumerate(CELLS):
        yield "challenge" if cell == "combo" else "development", cell, slice(128*i, 128*(i+1))


def table(name, rows, write):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    expected = buf.getvalue().encode()
    dest = OUT / f"p08_encoder_{name}.csv"
    if write and not dest.exists():
        dest.write_bytes(expected)
    require(dest.read_bytes().replace(b"\r\n", b"\n") == expected, f"{name} differs")
    print(dest.name, len(rows), "verified")


def publish_history(rows, series, write):
    history = []
    for i, row in enumerate(rows):
        record = {key: row[key] for key in ("split", "firmware", "parent_id", "member")}
        for model in FAMILIES:
            for k, metric in enumerate(METRICS):
                record[f"{model}_{metric}_mrad"] = series[model][i, k]
        history.append(record)
    table("histories", history, write)


def aggregate(rows, write):
    saved = read(OUT / "p08_encoder_histories.csv")
    for original, current in zip(rows, saved, strict=True):
        for k in ("split", "firmware", "parent_id", "member"):
            require(original[k] == current[k], "history order")
    series = {m: np.array([[float(r[f"{m}_{k}_mrad"]) for k in METRICS] for r in saved])
              for m in FAMILIES}
    summary, pairs = [], []
    draws = np.random.default_rng(881218).integers(0, 64, size=(2000, 64))
    for split, cell, ix in groups():
        for m in FAMILIES:
            a = series[m][ix]
            row = dict(split=split, firmware=cell, model=m, seeds=1 if m == "wide2" else 3,
                       parents=64, histories=len(a))
            for j, key in enumerate(METRICS):
                row[f"{key}_mrad"] = a[:, j].mean()
                row[f"{key}_p95_mrad"] = np.percentile(a[:, j], 95)
                row[f"{key}_worst_mrad"] = a[:, j].max()
            summary.append(row)
        for m, control in PAIRS:
            diff = series[m][ix] - series[control][ix]
            grouped = diff.reshape(-1, 64, 2, len(METRICS)).mean(axis=(0, 2))
            lo, hi = np.percentile(grouped[draws].mean(1), [2.5, 97.5], axis=0)
            for j, metric in enumerate(METRICS):
                d = grouped[:, j]
                pairs.append(dict(split=split, firmware=cell, model=m, control=control,
                                  metric=metric, parents=64, delta_mrad=d.mean(),
                                  lo_mrad=lo[j], hi_mrad=hi[j], improved=int((d < -1e-9).sum()),
                                  tied=int((abs(d) <= 1e-9).sum()), worse=int((d > 1e-9).sum())))
    table("score", summary, write)
    table("pairs", pairs, write)


def score(rows, ref, forecasts, write):
    truth = field(rows, "q")
    require(truth.shape == (896, 5, 200), "truth")
    results, runs = {}, []
    for (model, seed), (pred, chosen) in forecasts.items():
        err = losses(pred, chosen, truth, ref)
        results.setdefault(model, []).append(err)
        for split, cell, ix in groups():
            means = err[ix].mean(0)
            runs.append(dict(split=split, firmware=cell, model=model, seed=seed, parents=64,
                             histories=len(err[ix]), action_mrad=means[0], position_mrad=means[1],
                             regret_mrad=means[2]))
    require([len(results[m]) for m in FAMILIES] == [1, 3, 3, 3], "replicates")
    table("runs", runs, write)
    publish_history(rows, {m: np.mean(results[m], axis=0) for m in FAMILIES}, write)
    aggregate(rows, write)


def self_test():
    ref = np.zeros((3, 200))
    truth = np.broadcast_to(np.array([0., 1., -1., 2., -3.])[None, :, None]/1000, (3, 5, 200))
    pred = truth.copy()
    pred[1] += .001
    pred[2, 1, 100:] += .002
    idx = choices(pred, ref)
    np.testing.assert_array_equal(idx, [0, 2, 0])
    np.testing.assert_allclose(losses(pred, idx, truth, ref), [[0, 0, 0], [0, 1, 1],
                               [np.sqrt(2)/4, np.sqrt(2)/5, 0]], atol=1e-12, rtol=0)
    print("Synthetic exact, common shift, partial differential and selection checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--public", action="store_true")
    action.add_argument("--score", action="store_true")
    parser.add_argument("--expect")
    parser.add_argument("--write", action="store_true", help="Create missing tables during scoring")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.public:
        aggregate(metadata(), False)
    else:
        records = metadata()
        reference, forecasts, tag = preflight(records)
        if args.score:
            require(args.expect == tag, "pre-score digest required")
            score(records, reference, forecasts, args.write)
