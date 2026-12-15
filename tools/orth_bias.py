"""AS-010OV. Exploratory calibration slopes on the seen friction family."""
from pathlib import Path
import csv
from hashlib import sha256

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def slope(x, y):
    t = x-x.mean(axis=-1, keepdims=True)
    return (t*y).sum(-1)/(t*t).sum(-1)


def report():
    m = rows("orth_manifest")
    assert [int(r["local_column"]) for r in m] == list(range(1, 1537))
    seen = [r["source"] in ("base", "gear", "filter", "both") for r in m]
    parents = np.array([r["parent_id"] for r in m])[seen].reshape(48, 16)
    assert (parents == parents[:, :1]).all() and len(np.unique(parents)) == 48
    x = np.array([float(r["friction_scale"]) for r in m])[seen].reshape(48, 16)
    assert (x == x[:, :1]).all()
    x = x[:, 0]
    train = {r["parent_id"]: float(r["friction_scale"]) for r in rows("mismatch_manifest")
             if r["split"] == "train"}
    assert len(train) == 96 and set(train).isdisjoint(parents[:, 0])
    constant = {"unit": 1., "range_center": 1.05, "training_median": np.median(list(train.values()))}
    models = {}
    for r in rows("orth_score_checks"):
        if not r["estimate_sha256"]:
            continue
        assert r["panel"] == "pred"
        name = r["model"]
        with np.load(ROOT/"local/orth/pred"/f"{name}_{r['seed']}.npz", allow_pickle=False) as f:
            a = f["estimate"].astype("<f8")
        assert sha256(a.tobytes()).hexdigest() == r["estimate_sha256"]
        models.setdefault(name, []).append(a[:, seen, 6].reshape(2, 48, 16))
    assert len(models) == 9 and sum(map(len, models.values())) == 23
    for name, k in constant.items():
        models[name] = [np.full((2, 48, 16), k)]
    primary = {(r["model"], r["view"]): float(r["friction_mae"]) for r in rows("orth_score")
               if r["group"] == "seen" and r["friction_mae"]}
    draw = np.random.default_rng(92026).integers(48, size=(2000, 48))
    for v, view in enumerate(("nominal", "stress")):
        for model, arr in models.items():
            e = np.stack(arr)[:, v]
            mae = np.abs(e-x[None, :, None]).mean((0, 2))
            y = e.mean((0, 2))
            fixed = model in constant
            if not fixed:
                assert abs(primary[model, view]-mae.mean()) < 1e-10
            slopes = slope(x[draw], y[draw]) if not fixed else np.zeros(len(draw))
            lo, hi = np.quantile(slopes, [.025, .975])
            bias = y-x
            row = dict(view=view, model=model, parents=len(x), traces=768, seeds=len(arr),
                       true_mean=x.mean(), estimate_mean=y.mean(), true_sd=x.std(), estimate_sd=y.std(),
                       mae=mae.mean(), bias=bias.mean(), low_parents=int((x<1).sum()),
                       low_bias=bias[x<1].mean(), high_parents=int((x>=1).sum()), high_bias=bias[x>=1].mean(),
                       slope=0. if fixed else slope(x, y), slope_lo=lo, slope_hi=hi,
                       correlation=None if fixed else np.corrcoef(x, y)[0, 1])
            for label, k in constant.items():
                delta = mae-np.abs(x-k)
                left, right = np.quantile(delta[draw].mean(1), [.025, .975])
                row[label+"_delta"] = delta.mean()
                row[label+"_lo"] = left
                row[label+"_hi"] = right
            yield row


if __name__ == "__main__":
    data = list(report())
    assert len(data) == 24
    with (OUT/"orth_bias.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)
    print("Verified 23 frozen arrays and 18 seen MAEs; wrote", len(data), "rows.")
