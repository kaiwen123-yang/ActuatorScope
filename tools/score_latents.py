"""AS-010JL. Post-hoc simulated state and parameter diagnostics.
Only --score reads state labels. --self-test runs synthetic checks without project data.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = (5101, 5102, 5103)
MODELS = dict(gray=(0,), gru=SEEDS, prior=SEEDS, joint=SEEDS, refine=SEEDS, naid=SEEDS)
VIEWS = ("nominal", "stress")
FIELDS = ("q", "w", "iSense", "outer", "shaft", "ratio", "friction", "hz")
UNITS = ("rad", "rad/s", "A", "Nm", "Nm", "1", "1", "Hz")
FACTORS = dict(ratio=(.75, 1.20), friction_scale=(1., 1.25), hz=(210, 110, 320), moving=(0, 1))
CELLS = list(product(*FACTORS.values()))
PARENTS, TRACES, NBOOT = 48, 2304, 2000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(x, dtype):
    return sha256(np.asarray(x, dtype=dtype).tobytes(order="C")).hexdigest()


def preflight(root):
    """Keep an in-memory snapshot of all estimates before opening simulator labels."""
    frozen, records = {}, []
    for model, seeds in MODELS.items():
        entries = []
        for seed in seeds:
            with np.load(root / f"{model}_{seed}.npz", allow_pickle=False) as f:
                x = f["estimate"].astype(float)
            require(x.shape == (2, TRACES, 8) and np.isfinite(x).all(),
                    f"invalid estimate for {model}_{seed}")
            if model == "prior":
                require(np.all(x[..., 5:] == x[0, 0, 5:]), "prior parameters must be constant")
            entries.append(x)
            records.append(dict(model=model, seed=seed, views=2, traces=TRACES, columns=8,
                                estimate_sha_f32=digest(x, "<f4"),
                                estimate_sha256=digest(x, "<f8")))
        frozen[model] = np.stack(entries)
    # A complete freeze_joint run writes this independent FP32 receipt.
    ledger = OUT / "joint_training.csv"
    if ledger.exists():
        with ledger.open(encoding="utf-8-sig", newline="") as f:
            prior = list(csv.DictReader(f))
        values = {(r["model"], int(r["seed"])): r["estimate_sha_f32"] for r in prior}
        expected = {(r["model"], r["seed"]): r["estimate_sha_f32"] for r in records}
        require(len(prior) == len(records) and values == expected, "freeze receipt mismatch")
        print("Checked all estimate_sha_f32 values against joint_training.csv")
    else:
        print("No joint_training.csv. Verify the aggregate digest against the frozen run.")
    receipt = sha256("".join(r["estimate_sha256"] for r in records).encode()).hexdigest()
    print(f"Verified {len(records)} estimate arrays. SHA-256 {receipt}", flush=True)
    return frozen, records


def read_truth():
    with (OUT / "factorial_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["local_column"]))
    # Only 600 ms state labels are needed. No future angle labels or model scores.
    state = loadmat(ROOT / "local/factorial/labels.mat", variable_names=["state"])["state"]
    return align_truth(rows, state)


def align_truth(rows, state):
    require(len(rows) == TRACES and state.shape == (TRACES, 5) and np.isfinite(state).all(),
            "incomplete state labels")
    parents = sorted({r["parent_id"] for r in rows})
    require(len(parents) == PARENTS, "unexpected parent count")
    index = np.full((PARENTS, len(CELLS), 2), -1, int)
    theta = np.empty((TRACES, 3))
    for i, r in enumerate(rows):
        require(int(r["local_column"]) == i+1 and digest(state[i], "<f4") == r["state_sha256"],
                f"column or state hash mismatch at {i+1}")
        cell = tuple(float(r[key]) for key in FACTORS)
        c = CELLS.index(cell)
        pos = parents.index(r["parent_id"]), c, ("A", "B").index(r["member"])
        require(index[pos] == -1 and int(r["condition"]) == c+1, "invalid factorial assignment")
        index[pos] = i
        theta[i] = cell[:3]
    require(np.all(index >= 0), "missing factorial cell")
    require(len(set(r["trace_id"] for r in rows)) == TRACES, "duplicate trace")
    pairs = np.array([r["pair_id"] for r in rows])[index]
    require(np.unique(pairs).size == TRACES//2 and np.array_equal(pairs[..., 0], pairs[..., 1]),
            "invalid A/B membership")
    return np.column_stack([state, theta]), index


def bootstrap():
    draw = np.random.default_rng(92026).integers(PARENTS, size=(NBOOT, PARENTS))
    weight = np.zeros((NBOOT, PARENTS))
    np.add.at(weight, (np.arange(NBOOT)[:, None], draw), 1.)
    return weight/PARENTS


def bounds(samples):
    return np.quantile(samples, [.025, .975], axis=0)


def errors(e):
    """Shape S x P x C x 2 x 8. Reduce seeds and members before parents."""
    return np.stack([e.mean((0, 3)), np.abs(e).mean((0, 3)), (e*e).mean((0, 3))], axis=-1)


def summarize(parent, weight=None):
    # Root of pooled second moment. Never take the absolute value of a seed-averaged error.
    center = parent.mean(0)
    center[..., 2] = np.sqrt(center[..., 2])
    if weight is None:
        return center
    samples = np.einsum("bp,p...->b...", weight, parent)
    samples[..., 2] = np.sqrt(samples[..., 2])
    return center, samples


def emit_metrics(table, info, parent, weight=None):
    if weight is None:
        values = summarize(parent)
    else:
        values, samples = summarize(parent, weight)
        low, high = bounds(samples)
    for k, field in enumerate(FIELDS):
        row = dict(**info, field=field, unit=UNITS[k])
        for j, metric in enumerate(("bias", "mae", "rmse")):
            row[metric] = values[k, j]
            if weight is not None:
                row[metric+"_lo"], row[metric+"_hi"] = low[k, j], high[k, j]
        table.append(row)


def contrasts():
    grid = np.array(CELLS)
    for j, (factor, levels) in enumerate(FACTORS.items()):
        for target in levels[1:]:
            a = np.flatnonzero(grid[:, j] == levels[0])
            b = np.flatnonzero(grid[:, j] == target)
            other = np.arange(grid.shape[1]) != j
            require(np.array_equal(grid[a][:, other], grid[b][:, other]), "unmatched factor")
            yield j, a, b, dict(factor=factor, initial=levels[0], changed=target,
                                matched_per_seed=PARENTS*len(a)*2)


def directions(delta, truth_change, weight):
    # One direction vote per seed and matched member. Missing movement is a tie.
    oriented = delta/truth_change
    success = oriented > 1e-6
    reverse = oriented < -1e-6
    tie = ~(success | reverse)
    err = delta-truth_change
    metrics = dict(mean_delta=delta, fraction_recovered=oriented,
                   delta_mae=np.abs(err), delta_rmse=err**2,
                   correct_rate=success, tie_rate=tie, reverse_rate=reverse)
    row = dict(true_delta=truth_change, comparisons=delta.size, correct=int(success.sum()),
               ties=int(tie.sum()), reverse=int(reverse.sum()))
    for label, value in metrics.items():
        parent = value.mean(axis=(0, 2, 3))
        row[label] = np.sqrt(parent.mean()) if label == "delta_rmse" else parent.mean()
        if weight is not None:
            dist = np.einsum("bp,p->b", weight, parent)
            if label == "delta_rmse":
                dist = np.sqrt(dist)
            row[label+"_lo"], row[label+"_hi"] = bounds(dist)
    return row


def audit_changes(out, info, estimate, seeds, weight):
    for j, a, b, spec in contrasts():
        delta = estimate[:, :, b, :, 5:] - estimate[:, :, a, :, 5:]
        for k, field in enumerate(FIELDS[5:]):
            key = dict(**info, **spec, field=field, unit=UNITS[k+5])
            v = delta[..., k]
            if k == j:
                step = spec["changed"]-spec["initial"]
                out["directions"].append(dict(**key, **directions(v, step, weight)))
                for idx, seed in enumerate(seeds):
                    out["direction_runs"].append(dict(**key, seed=seed,
                        **directions(v[idx:idx+1], step, None)))
            else:
                # This parameter did not change in the simulation, including
                # under motion. Changes in its estimate indicate sensitivity.
                parent = np.abs(v).mean(axis=(0, 2, 3))
                lo, hi = bounds(np.einsum("bp,p->b", weight, parent))
                out["crosstalk"].append(dict(**key, signed_delta=v.mean(),
                    abs_delta=parent.mean(), abs_delta_lo=lo, abs_delta_hi=hi))


def analyze(frozen, truth, index):
    out = {name: [] for name in ("summary", "cells", "runs", "directions", "direction_runs",
                                 "crosstalk", "comparisons")}
    weight = bootstrap()
    for view_id, view in enumerate(VIEWS):
        totals = {}
        for model, seeds in MODELS.items():
            info = dict(view=view, model=model, parents=PARENTS)
            x = frozen[model][:, view_id][:, index]
            err = x - truth[index]
            per_cell = errors(err)
            pooled = per_cell.mean(1)
            totals[model] = summarize(pooled, weight)
            emit_metrics(out["summary"], dict(**info, seeds=len(seeds), traces=TRACES), pooled, weight)
            for c, values in enumerate(CELLS):
                spec = dict(condition=c+1, **dict(zip(FACTORS, values)))
                emit_metrics(out["cells"], dict(**info, **spec, traces=2*PARENTS),
                             per_cell[:, c], weight)
            for i, seed in enumerate(seeds):
                emit_metrics(out["runs"], dict(**info, seed=seed, traces=TRACES),
                             errors(err[i:i+1]).mean(1))
            audit_changes(out, info, x, seeds, weight)
        for model, baseline in [("refine", m) for m in MODELS if m != "refine"] + [("joint", "prior")]:
            means, samples = totals[model]
            ctrl, ref_samples = totals[baseline]
            lo, hi = bounds(samples-ref_samples)
            for k, field in enumerate(FIELDS):
                for j, metric in enumerate(("mae", "rmse"), 1):
                    out["comparisons"].append(dict(view=view, model=model, reference=baseline,
                        parents=PARENTS, field=field, unit=UNITS[k], metric=metric,
                        result=means[k, j], baseline=ctrl[k, j], delta=means[k, j]-ctrl[k, j],
                        lo=lo[k, j], hi=hi[k, j]))
    return out


def self_test():
    # Exercise aggregation, signed high/low contrasts, hashes and grouping
    # using generated arrays only. Never read a project cache in this path.
    rows, states = [], np.zeros((TRACES, 5), dtype="f")
    for i, (p, c, member) in enumerate(product(range(PARENTS), range(24), ("A", "B"))):
        states[i] = i
        rows.append(dict(local_column=i+1, condition=c+1, parent_id=f"p{p:02d}", member=member,
                         pair_id=f"p{p}c{c}", trace_id=f"x{i}", state_sha256=digest(states[i], "<f4"),
                         **dict(zip(FACTORS, CELLS[c]))))
    t, index = align_truth(rows, states)
    corrupt = states.copy()
    corrupt[0, 0] = -1
    try:
        align_truth(rows, corrupt)
    except ValueError:
        pass
    else:
        raise ValueError("hash mismatch passed")
    frozen = {}
    for model, seeds in MODELS.items():
        x = np.tile(t[None, None], (len(seeds), 2, 1, 1))
        x[:, 1, :, 0] += 2.
        if model == "prior":
            x[..., 5:] = [.77, 1., 210.]
        if model == "joint":
            x[..., 5:] *= -1
            x[:, 0, :, 0] += np.array([-1., 0., 1.])[:, None]
        frozen[model] = x
    out = analyze(frozen, t, index)
    for row in out["directions"]:
        key = {"prior": "tie_rate", "joint": "reverse_rate"}.get(row["model"], "correct_rate")
        require(row[key] == 1 and row["comparisons"] == sum(row[k] for k in ("correct", "ties", "reverse")),
                "direction check failed")
    for row in out["summary"]:
        if row["field"] == "q":
            expected = 2. if row["view"] == "stress" else np.sqrt(2/3) if row["model"] == "joint" else 0.
            require(np.isclose(row["rmse"], expected), "pooled RMSE check failed")
    require(all(r["abs_delta"] == 0. for r in out["crosstalk"]), "cross-effect check failed")
    print("Synthetic data checks passed", {k: len(v) for k, v in out.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--self-test", action="store_true", help="synthetic checks only")
    group.add_argument("--score", action="store_true", help="open state labels and write tables")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    frozen, checks = preflight(ROOT / "local/joint")
    if not args.score:
        return
    truth, index = read_truth()
    tables = analyze(frozen, truth, index)
    tables["checks"] = checks
    for name, rows in tables.items():
        path = OUT / f"latent_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
        print(path.name, len(rows))


if __name__ == "__main__":
    main()
