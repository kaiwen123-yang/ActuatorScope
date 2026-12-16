"""AS-P09. Post-hoc paired X08 diagnostics using only published simulation scores.

Run python -B tools/p09_strata.py to verify. --write creates the derived table.
No access to model weights, MAT files, hidden states, or held-out v1 responses.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
DIGESTS = {
    "p08_combinations": "3a8380899e34af354800d4139daa888db09981c7c6566a64f2d62587e6d3dd8a",
    "p08_composition_histories": "f0826284a2a91826ec58ab7cfc58ce70354c9d2f62d01f2008cdea2bd90931d3",
    "p08_composition_pairs": "8236fb664119eaadad6e111ccc8cd7e46cd9d5275b3de27fa3e9fac4162fdd6b",
}
PARENTS = tuple(f"X08_{i:03d}" for i in range(1, 65))
GROUPS = {"primary": ("x_low", "x_high"), "x_low": ("x_low",),
          "x_high": ("x_high",), "x_out": ("x_out",)}
MODELS = ("dense_point", "cross_point")
STAGES = ("first", "updated")
METRICS = ("action", "position", "regret")
SEED = 881219
TOL = 1e-9


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    path = OUT / (name + ".csv")
    if name in DIGESTS:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == DIGESTS[name], "Input changed: " + name)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def panels():
    # Join by actual simulation keys, independent of row order.
    meta = read("p08_combinations")
    keys = {(src, par, mem) for src in ("x_low", "x_high", "x_out")
            for par in PARENTS for mem in "AB"}
    lookup = {(r["firmware"], r["parent_id"], r["member"]): int(r["strong"]) for r in meta}
    require(len(meta) == len(keys) and set(lookup) == keys, "X08 source layout")
    strong = np.array([lookup["x_low", p, "A"] for p in PARENTS])
    require(sorted(strong) == [0]*32 + [1]*32, "preload balance")
    require(all(v == strong[PARENTS.index(p)] for (_, p, _), v in lookup.items()),
            "inconsistent strength within parent")
    scores = {}
    for row in read("p08_composition_histories"):
        if row["stage"] in STAGES and row["model"] in MODELS:
            key = tuple(row[k] for k in ("stage", "model", "source", "parent", "member"))
            require(key not in scores, f"Duplicate {key}")
            scores[key] = [float(row[k]) for k in METRICS]
    require(set(scores) == {(s, m, *k) for s in STAGES for m in MODELS for k in keys},
            "Incomplete model comparison")
    # Shape per panel: 64 parents x sources x A/B x 2 models x 3 metrics.
    data = {}
    for stage in STAGES:
        for group, sources in GROUPS.items():
            values = np.array([[[[scores[stage, m, src, p, member] for m in MODELS]
                                 for member in "AB"] for src in sources] for p in PARENTS])
            require(np.isfinite(values).all() and (values >= 0).all(), "Invalid scores")
            data[stage, group] = values
    return data, strong


def intervals(delta):
    """Resample entire parent rows with the original seed and a common draw stream."""
    n, cols = delta.shape
    rng = np.random.default_rng(SEED)
    means = np.empty((200000, cols))
    for start in range(0, len(means), 2000):
        ix = rng.integers(n, size=(2000, n))
        # Count multiplicities to avoid indexing a large [draw, parent, metric] tensor.
        freq = np.bincount((ix + n*np.arange(len(ix))[:, None]).ravel(),
                           minlength=len(ix)*n).reshape(len(ix), n)
        means[start:start+len(ix)] = np.einsum("bp,pm->bm", freq, delta) / n
    return [np.quantile(means[:size], [.025, .975], axis=0) for size in (2000, 200000)]


def summarize():
    data, strong = panels()
    old = {(r["source"], r["test"], r["control"], r["metric"]): r
           for r in read("p08_composition_pairs")}
    rows = []
    for label, mask in (("all", strong >= 0), ("weak", strong == 0), ("strong", strong == 1)):
        ids = np.asarray(PARENTS)[mask]
        # Build one column for each (stage, source group, metric). Within a parent,
        # each source and member receives equal weight, never an extra bootstrap vote.
        block = {key: raw[mask].mean((1, 2)) for key, raw in data.items()}
        matrix = np.concatenate([v[:, 1] - v[:, 0] for v in block.values()], axis=1)
        small, large = intervals(matrix)
        for i, ((stage, group), values) in enumerate(block.items()):
            for j, metric in enumerate(METRICS):
                col = i*len(METRICS) + j
                d = matrix[:, col]
                win, tie, loss = (d < -TOL).sum(), (abs(d) <= TOL).sum(), (d > TOL).sum()
                if label == "all":
                    ref = old[group, stage+"/cross_point", stage+"/dense_point", metric]
                    np.testing.assert_allclose([d.mean(), *small[:, col]],
                                               [float(ref[k]) for k in ("delta", "lo", "hi")],
                                               atol=1e-8, rtol=1e-8)
                    require([win, tie, loss] == [int(ref[k]) for k in ("win", "tie", "loss")],
                            "P08 paired counts changed")
                positive = np.flatnonzero(d > TOL)
                top = positive[np.argsort(-d[positive], kind="stable")[:3]]
                share = d[top].sum()/d[positive].sum() if len(positive) else 0.
                # Peaks refer to a single history, distinct from the ranked parent means.
                raw = data[stage, group][mask]
                changes = raw[..., 1, j] - raw[..., 0, j]
                p, s, m = np.unravel_index(changes.argmax(), changes.shape)
                rows.append(dict(stage=stage, group=group, preload=label, metric=metric,
                                 parents=len(d), histories=changes.size,
                                 dense_mrad=values[:, 0, j].mean(), cross_mrad=values[:, 1, j].mean(),
                                 delta_mrad=d.mean(), lo_2k=small[0, col], hi_2k=small[1, col],
                                 lo_200k=large[0, col], hi_200k=large[1, col],
                                 wins=win, ties=tie, losses=loss,
                                 top_loss_parents="|".join(ids[top]), top_share=share,
                                 max_delta_history=f"{ids[p]}_{GROUPS[group][s]}_{'AB'[m]}",
                                 max_delta_mrad=changes[p, s, m]))
    require(len(rows) == 72, "Incorrect strata count")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write only the derived P09 table")
    args = parser.parse_args()
    rows = summarize()
    if args.write:
        with (OUT / "p09_strata.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    stored = read("p09_strata")
    require(len(stored) == len(rows), "Output row count")
    for a, b in zip(rows, stored):
        require(list(a) == list(b), "Output schema")
        for k, val in a.items():
            if isinstance(val, str):
                require(val == b[k], "Mismatch in " + k)
            else:
                np.testing.assert_allclose(val, float(b[k]), atol=1e-9, rtol=1e-9, err_msg=k)
    print("Verified 24 existing paired comparisons and 72 diagnostic rows. No new parents.")


if __name__ == "__main__":
    main()
