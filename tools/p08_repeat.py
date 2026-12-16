"""AS-P08N. Fresh simulation validation of the fixed calibration fallback."""
import argparse

import numpy as np
from scipy.io import loadmat
from p08_predict import DATA, OUT, checked, digest, records, csv_bytes
from p08_score import require, rms, effects, publish
from p08_transfer import check_columns, calibrate

LOCK = OUT/"p08_repeat_lock.csv"
FILE = DATA/"n_forecasts.npz"
RULES = ("point", "midpoint", "history", "always5", "on_tie", "adaptive", "adaptive_on_tie")


def forecast(rows, write):
    import p08_world as wm
    check_columns()
    x = loadmat(DATA/"n_inputs.mat")
    u = checked(x["plans"], rows, "plans")
    np.testing.assert_array_equal(u[:128], u[128:])
    info = calibrate(rows, u, records(OUT/"p08_repeat_obs.csv"), DATA/"n_observations.mat")
    fixed, active = info["choice"][:, 3], info["choice"][:, 4]
    h = checked(x["past"], rows, "past")[:, :6, -120:].transpose(0, 2, 1)
    matched = (h[:128] == h[128:]).all((1, 2))
    estimate, scores = [], []
    for sl in (slice(128), slice(128, 256)):
        b = wm.observe(h[sl])
        scores.append(b.score[:, 0, [0, 3]])
        # Original plus two signs of the strongest correction. No future telemetry.
        estimate.append(wm.imagine(b, u[sl][:, [0, 5, 6]])[:, [0, 3]])
    scores = np.concatenate(scores)
    q = np.concatenate(estimate)
    np.testing.assert_array_equal(q[:128][matched], q[128:][matched])
    point = scores.argmin(1)
    tie = scores[:, 0] == scores[:, 1]
    weights = np.column_stack([point, np.full(256, .5), np.where(tie, .5, point), fixed,
                               np.where(tie, fixed, point), active, np.where(tie, active, point)])
    values = dict(q=q, scores=scores, tie=tie, matched=np.tile(matched, 2),
                  menu=info["menu"], weights=weights)
    require(all(np.isfinite(a).all() for a in values.values()), "invalid prediction")
    ledger = csv_bytes([dict(name=k, sha256=digest(a)) for k, a in values.items()])
    if not FILE.exists():
        np.savez(FILE, **values)
    if not LOCK.exists() and write:
        LOCK.write_bytes(ledger)
    require(LOCK.read_bytes().replace(b"\r\n", b"\n") == ledger, "changed lock")
    print("Frozen", len(rows), "target trials. Equal inputs:", matched.sum(), "pairs. Ties:", tie.sum())


def replay(rows):
    with np.load(FILE) as f:
        v = dict(f)
    for row in records(LOCK):
        require(digest(v[row["name"]]) == row["sha256"], "array changed")
    truth = checked(loadmat(DATA/"n_labels.mat")["q"], rows, "q")
    effect = 1000*effects(truth.astype(float))[:, -2:]
    bank = v["q"].astype(float)
    predicted = 1000*(bank[:, :, 1:] - bank[:, :, :1])
    table = []
    for j, name in enumerate(RULES):
        w = v["weights"][:, j, None, None]
        x = predicted[:, 0]*(1.-w) + predicted[:, 1]*w
        err = rms(x-effect).mean(1)
        for i, r in enumerate(rows):
            table.append(dict(rule=name, parent=r["parent_id"], member=r["member"],
                              object=r["firmware"], matched=int(v["matched"][i]),
                              tie=int(v["tie"][i]), low_weight=float(w[i, 0, 0]),
                              probe=int(v["menu"][i]) if name.startswith("adaptive") else
                              (3 if name in ("always5", "on_tie") else -1), error=err[i]))
    return table


def compare(rows):
    result, pairs = [], []
    layout = [(g, f"N08_{i:03d}", m) for g in ("base", "limit80") for i in range(1, 65) for m in "AB"]
    a = {}
    for name in RULES:
        r = [v for v in rows if v["rule"] == name]
        require(layout == [(t["object"], t["parent"], t["member"]) for t in r], "layout")
        a[name] = np.array([float(t["error"]) for t in r])
    tie = np.array([int(t["tie"]) for t in r], bool)
    match = np.array([int(t["matched"]) for t in r], bool)
    np.testing.assert_array_equal(a["on_tie"], np.where(tie, a["always5"], a["history"]))
    for group, mask in (("all", np.ones(256, bool)), ("matched", match), ("other", ~match)):
        for name, x in a.items():
            select = mask.reshape(2, 64, 2).any((0, 2))
            if not mask.any():
                continue
            result.append(dict(group=group, method=name, parents=select.sum(), trials=mask.sum(),
                               ties=tie[mask].sum(), mean=x[mask].mean(), p95=np.quantile(x[mask], .95),
                               worst=x[mask].max()))
    idx = np.random.default_rng(881222).integers(64, size=(2000, 64))
    for control in ("history", "always5", "point", "adaptive_on_tie"):
        d = (a["on_tie"] - a[control]).reshape(2, 64, 2).mean((0, 2))
        lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
        pairs.append(dict(test="on_tie", control=control, delta=d.mean(), lo=lo, hi=hi,
                          wins=(d < -1e-9).sum(), ties=(abs(d) <= 1e-9).sum(), losses=(d > 1e-9).sum(),
                          p95_delta=np.quantile(a["on_tie"], .95)-np.quantile(a[control], .95)))
    print("Both primary tests pass:", all(t["hi"] < 0 and t["p95_delta"] <= 0 for t in pairs[:2]))
    return result, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--replay", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    meta = records(OUT/"p08_repeat.csv")
    if args.freeze:
        forecast(meta, args.write)
    else:
        require(not args.write or args.replay, "replay to write")
        if args.replay:
            publish("repeat_records", replay(meta), args.write)
        table, pairs = compare(records(OUT/"p08_repeat_records.csv"))
        publish("repeat_summary", table, args.write)
        publish("repeat_pairs", pairs, args.write)
