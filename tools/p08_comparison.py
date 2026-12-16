"""AS-P08XV. Compare the frozen response models, preserving paired parent groups."""
import argparse

import numpy as np
from scipy.io import loadmat
from p08_compose import frozen, GROUPS
from p08_predict import OUT, DATA, CUT, LATE, checked, records
from p08_score import rms, effects, metrics, publish, require, MEASURES


def replay():
    forecasts = frozen()
    meta = records(OUT/"p08_combinations.csv")
    layout = [(g, f"X08_{i:03d}", a) for g in GROUPS for i in range(1, 65) for a in "AB"]
    require(layout == [(r["firmware"], r["parent_id"], r["member"]) for r in meta], "layout")
    r = checked(loadmat(DATA/"x_inputs.mat", variable_names=["ref"])["ref"], meta, "reference")
    y = checked(loadmat(DATA/"x_labels.mat", variable_names=["q"])["q"], meta, "q")
    table = []
    for key, pred in forecasts.items():
        if key.endswith("_pick") or key == "spread":
            continue
        stage, model = key.split("_", 1)
        if stage == "first":
            runs = [("first", metrics(pred, y, r)),
                    ("prior", metrics(pred[:, LATE, CUT:], y[:, LATE, CUT:], r[:, CUT:]))]
        else:
            runs = [("updated", metrics(pred, y[:, LATE, CUT:], r[:, CUT:]))]
        for tag, m in runs:
            for row, scores in zip(meta, m):
                table.append(dict(stage=tag, model=model, source=row["firmware"],
                                  parent=row["parent_id"], member=row["member"],
                                  **{k: format(v, ".12g") for k, v in zip(MEASURES, scores)}))
    # No calibration on X08. The old spread applies only to old_weighted.
    q = next(float(row["cut"]) for row in records(OUT/"p08_radii.csv")
             if row["scale"] == "action" and row["source"] == "base")
    err = rms(effects(y.astype(float))-effects(forecasts["first_old_weighted"].astype(float)))*1000
    upper = np.maximum(.05, forecasts["spread"])*q
    coverage = []
    for i, group in enumerate(GROUPS):
        sl = slice(128*i, 128*(i+1))
        ok = (err[sl] <= upper[sl]).reshape(64, 2, 4)
        coverage.append(dict(source=group, model="old_weighted", parents=64, threshold=q,
                             covered=int(ok.all((1, 2)).sum()), missed=int((~ok).sum()),
                             radius_mrad=upper[sl].mean(), error_mrad=err[sl].mean()))
    return table, coverage


def summarize(rows):
    data = {}
    for row in rows:
        item = data.setdefault((row["stage"], row["model"]), np.full((3, 64, 2, 3), np.nan))
        g, p, b = GROUPS.index(row["source"]), int(row["parent"][-3:])-1, "AB".index(row["member"])
        require(0 <= p < 64 and np.isnan(item[g, p, b]).all(), "duplicate history")
        item[g, p, b] = [float(row[k]) for k in MEASURES]
    require(len(data) == 29 and all(np.isfinite(v).all() for v in data.values()), "incomplete grid")
    tests = []
    for stage in ("first", "updated"):
        for other in ("dense_point", "old_point", "cross_weighted", "cross_uniform"):
            tests.append(((stage, "cross_point"), (stage, other)))
    tests.append((("first", "cross_point"), ("first", "wide2")))
    for m in ("cross_point", "cross_weighted", "old_point", "dense_point"):
        tests.append((("updated", m), ("prior", m)))
    index = np.random.default_rng(881219).integers(64, size=(2000, 64))
    main, pairs = [], []
    for j, group in enumerate((*GROUPS, "primary")):
        sl = slice(j, j+1) if j < 3 else slice(2)
        for (stage, model), array in data.items():
            a = array[sl]
            row = dict(stage=stage, model=model, source=group, parents=64, histories=a.size//3)
            for k, name in enumerate(MEASURES):
                row[name] = a[..., k].mean()
                row[name+"_p95"] = np.quantile(a[..., k], .95)
                row[name+"_max"] = a[..., k].max()
            main.append(row)
        for left, right in tests:
            avg = (data[left][sl] - data[right][sl]).mean((0, 2))
            lo, hi = np.quantile(avg[index].mean(1), [.025, .975], axis=0)
            for k, metric in enumerate(MEASURES):
                delta = avg[:, k]
                pairs.append(dict(source=group, test="/".join(left), control="/".join(right),
                                  metric=metric, delta=delta.mean(), lo=lo[k], hi=hi[k],
                                  win=(delta < -1e-9).sum(), tie=(abs(delta) <= 1e-9).sum(),
                                  loss=(delta > 1e-9).sum()))
    get = lambda s, m: next(x for x in main if x["source"] == s and x["model"] == m
                             and x["stage"] == "first")
    diff = next(x for x in pairs if x["test"] == "first/cross_point"
                and x["control"] == "first/dense_point" and x["source"] == "primary"
                and x["metric"] == "action")
    a, b = get("primary", "cross_point"), get("primary", "dense_point")
    checks = dict(upper_below_zero=diff["hi"] < 0, position=a["position"] <= b["position"],
                  tail=a["action_p95"] <= b["action_p95"])
    for g in GROUPS[:2]:
        checks[g] = get(g, "cross_point")["action"] < get(g, "dense_point")["action"]
    print("Primary", diff, "criteria", {k: bool(x) for k, x in checks.items()})
    print("All registered criteria passed:", all(checks.values()))
    return main, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    require(not args.write or args.replay, "need replay to write")
    if args.replay:
        rows, cov = replay()
        publish("composition_histories", rows, args.write)
        publish("composition_risk", cov, args.write)
    a, b = summarize(records(OUT/"p08_composition_histories.csv"))
    publish("composition", a, args.write)
    publish("composition_pairs", b, args.write)
    for r in a:
        if r["model"] in ("cross_point", "cross_weighted", "dense_point", "old_point", "wide2"):
            print(r["source"], r["stage"], r["model"],
                  *(round(float(r[k]), 4) for k in ("action", "action_p95", "position", "regret")))


if __name__ == "__main__":
    main()
