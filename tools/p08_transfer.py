"""AS-P08O. Transfer only the inferred saturation mode across a simulated reset."""
import argparse

import numpy as np
from scipy.io import loadmat
from p08_predict import DATA, OUT, records, checked, csv_bytes, digest
from p08_hidden_test import inputs, CACHE, LOCK
from p08_score import rms, effects, publish, require

SCALE = np.array([.0006, .08])
NAMES = ("point", "midpoint", "unmodified", "pulse1", "pulse3", "pulse5", "adaptive")
FILE = DATA/"o_decisions_v2.npz"
RECEIPT = OUT/"p08_transfer_v2_lock.csv"


def imagined(history, plans):
    import jax
    import jax.numpy as j
    import p08_world as wm

    def sensors(h, z, x, u):
        def model(a, state, config):
            _, theta = wm.d.decode(a[:11], h)
            matrix = wm.d.transition(theta[0], theta[2])
            def branch(command):
                def advance(v, ref):
                    nxt = wm.step(v, ref, matrix, theta[1], a[11:], config)
                    return nxt, v[j.array([0, 5])]
                return jax.lax.scan(advance, state, j.concatenate([h[-1:, 0], command[:-1]]))[1]
            return jax.vmap(branch)(u)
        return jax.vmap(model)(z, x, j.asarray(wm.MODES[[0, 3]]))

    b = wm.observe(history)
    return np.asarray(jax.jit(jax.vmap(sensors))(history, b.z[:, 0, [0, 3]],
                      b.state[:, 0, [0, 3]], plans), float)


def choose(pred, received):
    """Score one executed record only, at its observed source timestamps."""
    tick = np.arange(85)[None, :] - np.rint(received[:, :, 3]*1000).astype(int)
    use = (tick >= 0) & (received[:, :, 4] == 0)
    require(use.sum(1).min() > 0, "missing fresh telemetry")
    y = np.take_along_axis(pred, np.maximum(tick, 0)[:, None, :, None], axis=2)
    # Hidden state has angle at column 0. The log has the command first.
    err = (y-received[:, :, [1, 5]][:, None])/SCALE
    loss = np.where(use[:, None, :, None], err**2, 0.).sum((2, 3))
    return np.where(loss[:, 0] == loss[:, 1], .5, loss.argmin(1))


def check_columns():
    rng = np.random.default_rng(8119)
    pred = rng.normal(size=(5, 2, 85, 2))
    fresh = np.zeros((5, 85, 6))
    fresh[:, :, 3] = .001
    fresh[:, 1:, 0] = pred[:, 0, :-1, 0]
    fresh[:, 1:, 1] = pred[:, 1, :-1, 0]
    fresh[:, 1:, 5] = pred[:, 1, :-1, 1]
    np.testing.assert_array_equal(choose(pred, fresh), np.ones(5))
    fresh[:, :, 0] = np.nan
    np.testing.assert_array_equal(choose(pred, fresh), np.ones(5))
    np.testing.assert_array_equal(choose(pred[:, ::-1], fresh), np.zeros(5))
    np.testing.assert_array_equal(choose(pred*0, fresh), np.full(5, .5))


def independent(pred, slots):
    totals = [0., 0.]
    for index, (_, rotor, _, age, repeat, current) in enumerate(slots):
        tick = index - round(float(age)*1000)
        if repeat or tick < 0:
            continue
        for m in range(2):
            q, i = pred[m, tick]
            totals[m] += ((q-rotor)/.0006)**2 + ((i-current)/.08)**2
    return .5 if totals[0] == totals[1] else float(totals[1] < totals[0])


def decisions(write):
    rows, _, u, _ = inputs()
    meta = records(OUT/"p08_observation.csv")
    values = calibrate(rows, u, meta, DATA/"o_inputs.mat")
    if not FILE.exists():
        np.savez(FILE, **values)
    ledger = csv_bytes([dict(array=k, histories=len(v), sha256=digest(v)) for k, v in values.items()])
    if write and not RECEIPT.exists():
        RECEIPT.write_bytes(ledger)
    require(ledger == RECEIPT.read_bytes().replace(b"\r\n", b"\n"), "decisions changed")
    print("Frozen calibration decisions for 256 target trials.")


def calibrate(rows, u, meta, path):
    require(all(x["trace_id"] == y["trace_id"] and int(x["obs_seed"]) == int(y["obs_seed"])+2000000
                for x, y in zip(meta, rows)), "observation ordering")
    probes = checked(loadmat(path)["probe"], meta, "probe").transpose(0, 1, 3, 2)
    planned = u[:, [0, 1, 3, 5], :85]
    np.testing.assert_array_equal(probes[:, :, :120], np.repeat(probes[:, :1, :120], 4, 1))
    np.testing.assert_array_equal(probes[:, :, 120:, 0], planned)
    # Before any new measurement can be used, select the lowest informative pulse.
    pred = imagined(probes[:, 0, :120], planned)
    dist = np.sqrt(np.mean(((pred[:, 1]-pred[:, 0])/SCALE)**2, (2, 3)))
    informative = dist >= 1.
    menu = np.where(informative.any(1), informative.argmax(1), -1)
    ix = np.arange(256)
    fixed = np.stack([choose(pred[:, :, j], probes[:, j, 120:]) for j in range(4)], axis=1)
    separate = [[independent(pred[i, :, j], probes[i, j, 120:]) for j in range(4)] for i in ix]
    np.testing.assert_array_equal(fixed, separate)
    masked = probes.copy()
    masked[:, :, 120:, 0] = np.nan
    for j in range(4):
        np.testing.assert_array_equal(choose(pred[:, :, j], masked[:, j, 120:]), fixed[:, j])
    active = np.full(256, .5)
    take = ix[menu >= 0]
    active[take] = choose(pred[take, :, menu[take]], probes[take, menu[take], 120:])
    np.testing.assert_array_equal(active[take], fixed[take, menu[take]])
    # Never reuse the target member's calibration or propagate its counterpart's state.
    other = ix ^ 1
    require(all(rows[i]["parent_id"] == rows[k]["parent_id"] and rows[i]["member"] != rows[k]["member"]
                and rows[i]["firmware"] == rows[k]["firmware"] for i, k in zip(ix, other)), "cross-fit")
    return dict(choice=np.column_stack([fixed, active])[other], menu=menu[other], spread=dist[other])


def replay():
    rows, _, _, match = inputs()
    with np.load(FILE) as c, np.load(CACHE) as f:
        for row in records(RECEIPT):
            require(digest(c[row["array"]]) == row["sha256"], "decision digest")
        opts, menu = c["choice"], c["menu"]
        pred, fit = f["predictions"].astype(float), f["scores"]
        lock = records(LOCK)[0]
        require(digest(f["predictions"]) == lock["q_sha256"] and digest(fit) == lock["scores_sha256"],
                "target forecast")
    weights = np.column_stack([fit.argmin(1), np.full(256, .5), opts])
    y = checked(loadmat(DATA/"h_labels.mat")["q"], rows, "q")
    delta = 1000*effects(y.astype(float))[:, -2:]
    estimates = 1000*(pred[:, :, -2:] - pred[:, :, :1])
    result = []
    for j, name in enumerate(NAMES):
        w = weights[:, j, None, None]
        x = estimates[:, 0]*(1-w) + estimates[:, 1]*w
        error = rms(x-delta).mean(1)
        plan = menu if j == 6 else np.full(256, max(-1, j-2))
        for i, row in enumerate(rows):
            result.append(dict(method=name, parent=row["parent_id"], member=row["member"],
                               firmware=row["firmware"], matched=int(match[i%128]),
                               weight=weights[i, j], probe=plan[i], error=error[i]))
    return result


def summarize(data):
    result = []
    for subset in ("matched", "all"):
        by_model = {}
        for name in NAMES:
            rows = [r for r in data if r["method"] == name and (subset == "all" or int(r["matched"]))]
            e = np.array([float(r["error"]) for r in rows])
            w = np.array([float(r["weight"]) for r in rows])
            p = np.array([int(r["probe"]) for r in rows])
            flag = np.array([r["firmware"] == "limit80" for r in rows])
            keys = np.array([r["parent"] for r in rows])
            parents = np.unique(keys)
            require(len(parents)*4 == len(rows) and len(parents) == (32 if subset == "matched" else 64),
                    "parent counts")
            by_model[name] = np.array([e[keys == key].mean() for key in parents])
            result.append(dict(group=subset, method=name, parents=len(parents), histories=len(e),
                               mean=e.mean(), p95=np.quantile(e, .95), wrong=int(((w != .5) & (w != flag)).sum()),
                               midpoint=int((w == .5).sum()), correct=int((w == flag).sum()),
                               no_probe=int((p < 0).sum()), base=int((p == 0).sum()), pulse1=int((p == 1).sum()),
                               pulse3=int((p == 2).sum()), pulse5=int((p == 3).sum()),
                               mean_squared_multiplier=np.mean(np.array([0, 0, 1, 9, 25])[p+1])))
        ix = np.random.default_rng(881220).integers(len(parents), size=(2000, len(parents)))
        for rec in result[-len(NAMES):]:
            d = by_model[rec["method"]] - by_model["midpoint"]
            lo, hi = np.quantile(d[ix].mean(1), [.025, .975])
            rec.update(delta=d.mean(), lo=lo, hi=hi, wins=int((d < -1e-9).sum()), losses=int((d > 1e-9).sum()))
    return result


if __name__ == "__main__":
    check_columns()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--replay", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        decisions(args.write)
    else:
        require(not args.write or args.replay, "replay before writing")
        if args.replay:
            publish("transfer_records", replay(), args.write)
        publish("transfer", summarize(records(OUT/"p08_transfer_records.csv")), args.write)
