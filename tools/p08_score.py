"""AS-P08V. Score the frozen open-loop and feedback-update experiments separately."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from p08_predict import DATA, OUT, LEDGER, CUT, LATE, checked, load_inputs, csv_bytes, digest, records

GROUPS = ("base", "delay3", "kp80", "kp120", "limit80", "conditional", "combo")
MEASURES = ("action", "position", "regret")
CONTROLS = {"static": "wide2", "rx": "wide2", "coarse": "wide2",
            "coarse_rx": "wide2", "refresh": "prior"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def effects(x):
    return x[:, 1:] - x[:, :1]


def metrics(q, y, r):
    q, y, r = (np.asarray(a, float)*1000 for a in (q, y, r))
    pred, true = rms(q-r[:, None]), rms(y-r[:, None])
    choice = pred.argmin(1)
    loss = true[np.arange(len(true)), choice] - true.min(1)
    return np.stack([rms(effects(q)-effects(y)).mean(1), rms(q-y).mean(1), loss], 1)


def cache(name):
    with np.load(DATA/f"{name}_prediction.npz") as file:
        vals = dict(file)
    stamp = sha256()
    for k, a in sorted(vals.items()):
        stamp.update((k+str(a.shape)+a.dtype.str+digest(a)).encode())
    row = next(r for r in records(LEDGER) if r["view"] == name)
    require(stamp.hexdigest() == row["content_sha256"], name+" changed after freeze")
    return vals


def targets():
    ys, meta = [], []
    for pre, panel in (("", "source"), ("challenge_", "challenge")):
        rows = records(OUT/f"p08_{panel}.csv")
        q = loadmat(DATA/f"{pre}labels.mat", variable_names=["q"])["q"]
        ys.append(checked(q, rows, "q"))
        meta.extend(rows)
    layout = [(g, ("C" if g == "combo" else "P")+f"08_{p:03d}", m)
              for g in GROUPS for p in range(1, 65) for m in "AB"]
    require(layout == [(r["firmware"], r["parent_id"], r["member"]) for r in meta], "pair layout")
    return np.concatenate(ys), np.array([int(r["delay_ms"]) for r in meta])


def radii(agg, bank, fit, truth):
    # The risk target is time-RMS error of a contrast, not a pointwise band.
    error = 1000*rms(agg["effect"] - effects(truth.astype(float)))
    position = agg["position_spread"]
    scales = {"constant": np.ones_like(error),
              "fit": np.sqrt(fit.min(1)[:, None])*np.ones_like(error),
              "position": 1000*np.sqrt(position[:, 1:]**2+position[:, :1]**2),
              "action": 1000*agg["action_spread"]}
    result = []
    for name, value in scales.items():
        value = np.maximum(.05, value)
        normalized = (error/value).reshape(7, 64, 2, 4)
        calib = normalized[:6].max((0, 2, 3))
        quantile = np.sort(calib)[58]
        upper = quantile*value.reshape(7, 64, 2, 4)
        for k, group in enumerate(GROUPS):
            err = error.reshape(7, 64, 2, 4)[k]
            # Diagnostic comparison only. The main calibration always uses all six.
            scale_one = np.sort(normalized[k].max((1, 2)))[58] if k < 6 else None
            result.append(dict(scale=name, source=group, n_cal=64, order=59, cut=quantile,
                               cal_covered=int(sum(calib <= quantile)), n_parent=64,
                               covered=int(sum(normalized[k].max((1, 2)) <= quantile)),
                               radius_mrad=upper[k].mean(), error_mrad=err.mean(),
                               error_max_mrad=err.max(), misses=int((err > upper[k]+1e-10).sum()),
                               one_source_challenge_covered="" if k == 6 else
                               int(sum(normalized[6].max((1, 2)) <= scale_one))))
    np.testing.assert_allclose(effects(agg["q"]), agg["effect"], atol=1e-11)
    np.testing.assert_allclose(agg["weight"].sum(1), 1, atol=1e-12)
    require(bank.shape == (896, 15, 5, 200), "bank shape")
    return result


def replay():
    import p08_world as wm
    h, p, r = load_inputs()
    raw = cache("nominal")
    bank, fit = raw["q"], raw["score"]
    agg = wm.summarize(bank, fit)
    ids = np.arange(len(h))
    selected = fit.argmin(1)
    queue = 5*fit[:, ::5].argmin(1)
    models = {"wide2": raw["wide"], "bank_base": bank[:, 0],
              "hold": np.broadcast_to(raw["last"][:, None, None], p.shape),
              "command": p, "delay_only": bank[ids, queue], "best_fit": bank[ids, selected],
              "uniform": bank.mean(1, dtype=float), "weighted": agg["q"]}
    for v in ("rx", "coarse", "coarse_rx", "extra_step", "received"):
        cache(v)  # verify every forecast before opening labels
    y, delay = targets()
    models["given_delay"] = bank[ids, 5*(delay-1)]
    grids = {}
    for model, pred in models.items():
        grids["static", model] = metrics(pred, y, r)
    for v in ("rx", "coarse", "coarse_rx"):
        b = cache(v)
        for model, key in (("weighted", "q"), ("wide2", "wide")):
            grids[v, model] = metrics(b[key], y, r)
    prior = bank[:, :, LATE, CUT:]
    extra, new = cache("extra_step"), cache("received")
    # Holding one component fixed isolates the effects of propagation and mixing.
    refreshed = {
        "prior": agg["q"][:, LATE, CUT:],
        "extra_step": wm.summarize(extra["q"], extra["score"])["q"],
        "state_only": wm.summarize(new["q"], fit)["q"],
        "weights_only": wm.summarize(prior, new["score"])["q"],
        "updated": wm.summarize(new["q"], new["score"])["q"],
        "prior_base": prior[:, 0],
        "updated_base": new["q"][:, 0],
        "prior_point": prior[ids, selected],
        "updated_point": new["q"][ids, new["score"].argmin(1)]}
    for name, pred in refreshed.items():
        grids["refresh", name] = metrics(pred, y[:, LATE, CUT:], r[:, CUT:])
    parents = []
    for (task, method), values in grids.items():
        require(values.shape == (896, 3) and np.isfinite(values).all(), "score shape")
        for k, x in enumerate(values.reshape(7, 64, 2, 3)):
            for i, pair in enumerate(x):
                base = dict(task=task, method=method, source=GROUPS[k], parent=i+1)
                for j, m in enumerate(MEASURES):
                    for c, label in enumerate("AB"):
                        base[m+"_"+label] = format(pair[c, j], ".12g")
                parents.append(base)
    modes = []
    for i, g in enumerate(GROUPS):
        sl = slice(i*128, (i+1)*128)
        true = delay[sl]
        modes.append(dict(source=g, histories=len(true), delay=int(true[0]),
                          delay_only_correct=int((queue[sl]//5+1 == true).sum()),
                          bank_delay_correct=int((selected[sl]//5+1 == true).sum()),
                          effective_modes=np.mean(1/(agg["weight"][sl]**2).sum(1)),
                          **{f"mode{j}": int((selected[sl]%5 == j).sum()) for j in range(5)}))
    return parents, radii(agg, bank, fit, y), modes


def summarize(rows):
    lookup = {}
    for row in rows:
        key = row["task"], row["method"]
        g, i = GROUPS.index(row["source"]), int(row["parent"])-1
        grid = lookup.setdefault(key, np.full((7, 64, 2, 3), np.nan))
        require(0 <= i < 64 and np.isnan(grid[g, i]).all(), "duplicate")
        grid[g, i] = [[float(row[m+"_"+c]) for m in MEASURES] for c in "AB"]
    require(len(lookup) == 24 and len(rows) == 24*7*64, "missing scores")
    for grid in lookup.values():
        require(np.isfinite(grid).all() and np.all(grid >= 0), "nonfinite or negative")
    draws = np.random.default_rng(881218).integers(64, size=(2000, 64))
    table, pairs = [], []
    compare = [(t, m, CONTROLS[t]) for t, m in lookup if m != CONTROLS[t]]
    compare.extend(("static", "weighted", m) for m in ("best_fit", "delay_only", "uniform"))
    compare.extend(("refresh", "updated", m)
                   for m in ("extra_step", "state_only", "weights_only", "updated_point"))
    compare.extend([("refresh", "updated_point", "prior_point"),
                    ("refresh", "updated_base", "prior_base")])
    for k, name in enumerate(GROUPS+("development",)):
        span = slice(k, k+1) if k < 7 else slice(6)
        for (t, m), grid in lookup.items():
            x = grid[span]
            out = dict(task=t, method=m, source=name, parents=64, histories=x.size//3)
            for j, metric in enumerate(MEASURES):
                val = x[..., j]
                out.update({metric: val.mean(), metric+"_p95": np.quantile(val, .95),
                            metric+"_max": val.max()})
            table.append(out)
        for t, m, c in compare:
            diff = (lookup[t, m][span] - lookup[t, c][span]).mean((0, 2))
            lo, hi = np.quantile(diff[draws].mean(1), [.025, .975], axis=0)
            for j, metric in enumerate(MEASURES):
                v = diff[:, j]
                pairs.append(dict(task=t, source=name, method=m, control=c, metric=metric,
                                  delta=v.mean(), lo=lo[j], hi=hi[j], wins=int((v < -1e-9).sum()),
                                  ties=int((abs(v) <= 1e-9).sum()), losses=int((v > 1e-9).sum())))
    return table, pairs


def publish(name, rows, write):
    path = OUT/f"p08_{name}.csv"
    pretty = [{k: format(v, ".10g") if isinstance(v, (np.floating, float)) else v
               for k, v in r.items()} for r in rows]
    if write:
        path.write_bytes(csv_bytes(pretty))
    old = records(path)
    require(len(old) == len(pretty), name+" count")
    for x, y in zip(pretty, old):
        require(x.keys() == y.keys(), name+" schema")
        for k in x:
            if str(x[k]) != y[k]:
                require(np.isclose(float(x[k]), float(y[k]), atol=1e-8, rtol=1e-8), name+" "+k)
    print(name, len(old), "ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    require(not args.write or args.replay, "writing requires --replay")
    if args.replay:
        parents, bounds, mode = replay()
        for tag, data in (("world_parents", parents), ("radii", bounds), ("modes", mode)):
            publish(tag, data, args.write)
    table, pairs = summarize(records(OUT/"p08_world_parents.csv"))
    publish("world", table, args.write)
    publish("world_pairs", pairs, args.write)
    for r in table:
        if r["task"] in ("static", "refresh") and r["source"] in ("development", "combo"):
            print(r["source"], r["task"], r["method"], *(round(r[m], 5) for m in MEASURES))


if __name__ == "__main__":
    main()
