"""AS-P08T. Offline, post-P07 sensitivity to the first feedback deadline.

Default: verify the public summaries only. --replay runs the frozen zero-calibration
observer on local P07 inputs and scores only after all decisions have been made.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DATA = ROOT / "local/p07"
WINDOWS = (1, 5, 12, 17, 20, 25)  # ms between last received slot and first issue
VIEWS = ("nominal", "stress")
GROUPS = ("seen", "novel")
FAMILIES = ("PI", "PD")
PARENTS = tuple(f"P07_{i:03d}" for i in range(1, 65))
METRICS = ("regret", "tracking", "q_all", "effect", "centered", "fresh")
COUNTS = ("misses", "changes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        sink = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        sink.writeheader()
        for row in rows:
            sink.writerow({k: format(v, ".13g") if isinstance(v, (float, np.floating)) else v
                           for k, v in row.items()})


def truncate(history, window):
    # A known open-loop preload continues even while packets are unavailable.
    # The source clock of the last retained measurement never advances.
    require(window in WINDOWS and history.shape[1:] == (120, 6), "invalid window or history")
    end = 120 - (window - 1)
    h = np.empty_like(history)
    h[:, :end] = history[:, :end]
    h[:, end:, 0] = history[:, end:, 0]
    h[:, end:, 1:] = history[:, end-1:end, 1:]
    h[:, end:, 3] += np.arange(1, window) * .001
    h[:, end:, 4] = 1
    return h


def checked_records(rows, key, x):
    for i, row in enumerate(rows):
        require(sha256(x[:, i].astype("<f4").tobytes(order="F")).hexdigest()
                == row[key + "_sha256"], f"{key} digest {i}")


def predict():
    import jax
    from scipy.io import loadmat
    import p07_gray as gray

    require(jax.default_backend() == "cpu" and not jax.config.jax_enable_x64 and
            jax.config.jax_default_matmul_precision == "highest", "expected CPU f32 highest")
    rows = read("p07_manifest")
    layout = [(p, s, str(m), a) for p in PARENTS for s in ("base", "gear", "unseen", "unseen_gear")
              for m in range(2) for a in ("A", "B")]
    require(layout == [(r["parent_id"], r["source"], r["moving"], r["member"]) for r in rows],
            "P07 layout")
    x = loadmat(DATA / "confirm_inputs.mat", variable_names=["past", "stress", "ref"])
    checked_records(rows, "reference", x["ref"])
    for key in ("past", "stress"):
        checked_records(rows, key, x[key].transpose(0, 2, 1))
    h = np.concatenate([x[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    ref = np.tile(x["ref"].T, (2, 1))
    cal = np.zeros((128, 6), dtype="f")
    require(h.shape == (2048, 120, 6) and ref.shape == (2048, 200), "P07 inputs")
    forecast = {}
    frozen = next(r for r in read("p07_gray") if r["mode"] == "zero" and r["device"] == "cpu")
    for w in WINDOWS:
        masked = truncate(h, w)
        if w == 1:
            np.testing.assert_array_equal(masked, h)
        else:
            poison = h.copy()
            poison[:, 121-w:, 1:] = np.nan
            np.testing.assert_array_equal(truncate(poison, w), masked)
            np.testing.assert_array_equal(masked[:, :, 0], h[:, :, 0])
            require(np.isfinite(masked).all() and np.all(masked[:, 121-w:, 4] == 1), "suffix mask")
        ticks = np.arange(48) - np.rint(1000 * masked[:, 72:, 3])
        fresh = ((ticks >= 0) & (masked[:, 72:, 4] == 0)).sum(-1)
        batches = [gray._batch(masked[i:i+128], ref[i:i+128], cal) for i in range(0, 2048, 128)]
        y = np.concatenate([x[0] for x in batches])
        choice = np.concatenate([x[2] for x in batches])
        require(y.shape == (2048, 2, 5, 200) and np.isfinite(y).all(), "forecast shape")
        require(np.all(y[..., 0] == y[:, :1, :1, 0]), "one-tick delay")
        np.testing.assert_array_equal(y[:, 0, 0], y[:, 1, 0])
        np.testing.assert_array_equal(choice, rms(y.astype(float) - ref[:, None, None]).argmin(-1))
        if w == 1:
            same = sha256(y.astype("<f4").tobytes()).hexdigest() == frozen["qhat_sha256"]
            print("Identical to archived CPU forecast bytes:", same)
            require(sha256(choice.astype("<i8").tobytes()).hexdigest() == frozen["choice_sha256"],
                    "untruncated CPU choices differ from the P07 receipt")
        forecast[w] = (y, choice, fresh)
        print(f"{w:2d} ms: {len(choice)} histories, {choice.size} choices")
    return rows, ref.astype(float), forecast


def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def score(rows, ref, forecast):
    from scipy.io import loadmat

    q = loadmat(DATA / "confirm_labels.mat", variable_names=["q"])["q"]
    checked_records(rows, "q", q)
    truth = np.tile(q.transpose(1, 2, 3, 0), (2, 1, 1, 1)).astype(float)
    costs = 1000*rms(truth - ref[:, None, None])
    original = forecast[1][1]
    records = []
    for w, (y, choice, fresh) in forecast.items():
        error = (y.astype(float)-truth)*1000
        cost_error = 1000*rms(y-ref[:, None, None]) - costs
        tracking = np.take_along_axis(costs, choice[..., None], axis=-1)[..., 0]
        regret = tracking - costs.min(-1)
        values = dict(regret=regret, tracking=tracking, q_all=rms(error).mean(-1),
                      effect=rms(error[:, :, 1:, 1:]-error[:, :, :1, 1:]).mean(-1),
                      centered=rms(cost_error-cost_error.mean(-1, keepdims=True)),
                      fresh=np.broadcast_to(fresh[:, None], choice.shape),
                      misses=regret > 1e-7, changes=choice != original)
        # Parent = four histories in each of two sources per group. Seeds and
        # controllers do not increase the number of independent parents.
        for v, view in enumerate(VIEWS):
            for g, group in enumerate(GROUPS):
                for c, ctrl in enumerate(FAMILIES):
                    panel = {k: a.reshape(2, 64, 2, 8, 2)[v, :, g, :, c] for k, a in values.items()}
                    for i, p in enumerate(PARENTS):
                        records.append(dict(window_ms=w, view=view, group=group, controller=ctrl,
                            parent_id=p, histories=8, **{k: panel[k][i].mean() for k in METRICS},
                            **{k: int(panel[k][i].sum()) for k in COUNTS}))
    return records


def summarize(records):
    index = {(int(r["window_ms"]), r["view"], r["group"], r["controller"], r["parent_id"]): r
             for r in records}
    require(len(index) == len(records) == len(WINDOWS)*2*2*2*64, "timing parent layout")
    p07 = {(r["view"], r["group"], r["controller"], r["parent_id"]): float(r["regret"])
           for r in read("p07_score_parents") if r["model"] == "wide2" and r["policy"] == "zero"}
    for key, row in index.items():
        if key[0] == 1:
            require(int(row["changes"]) == 0 and abs(float(row["regret"])-p07[key[1:]]) < 1e-9,
                    "untruncated P07 mismatch")
        require(int(row["histories"]) == 8 and all(0 <= int(row[f]) <= 8 for f in COUNTS) and
                all(np.isfinite(float(row[f])) and float(row[f]) >= 0 for f in METRICS),
                "invalid parent value")
        require(float(row["fresh"]) <= 49-key[0], "unavailable packets counted as fresh")
    with (OUT / "p07_draws.csv").open(encoding="utf-8-sig") as f:
        require(tuple(f.readline().strip().split(",")) == PARENTS, "bootstrap order")
        draws = np.loadtxt(f, delimiter=",", dtype=int)
    require(draws.shape == (2000, 64) and draws.min() >= 0 and np.all(draws.sum(1) == 64),
            "bootstrap draws")
    times = next(r for r in read("p07_latency") if r["model"] == "wide2" and r["policy"] == "zero")
    ms = np.fromstring(times["samples_ns"], sep=" ") / 1e6
    require(ms.shape == (64,) and np.all(ms > 0), "prior timings")
    out = []
    for view in VIEWS:
        for group in GROUPS:
            for ctrl in (*FAMILIES, "equal"):
                families = FAMILIES if ctrl == "equal" else (ctrl,)
                for w in WINDOWS:
                    rows = [index[w, view, group, f, p] for p in PARENTS for f in families]
                    data = np.array([[float(r[k]) for k in METRICS] for r in rows])
                    parent = data.reshape(64, len(families), -1).mean(1)
                    if w == 1:
                        base = parent[:, 0]
                    d = parent[:, 0]-base
                    low, high = np.quantile(draws @ d/64, [.025, .975])
                    out.append(dict(window_ms=w, last_rx_ms=600-w, omitted_ms=w-1, view=view,
                        group=group, controller=ctrl, parents=64, histories=512,
                        decisions=len(rows)*8, **dict(zip(METRICS, parent.mean(0))),
                        **{k: sum(int(r[k]) for r in rows) for k in COUNTS},
                        delta_regret=d.mean(), low=low, high=high, better=int((d < -1e-9).sum()),
                        worse=int((d > 1e-9).sum()), prior_gpu_over=int((ms > w).sum()),
                        prior_gpu_calls=len(ms)))
    return out


def verify(result):
    published = read("p08_timing")
    require(len(result) == len(published), "summary layout")
    for a, b in zip(result, published):
        require(list(a) == list(b), "summary fields")
        for k, v in a.items():
            if isinstance(v, str):
                require(v == b[k], k)
            else:
                np.testing.assert_allclose(v, float(b[k]), rtol=1e-10, atol=1e-10, err_msg=k)
    print(f"Verified {len(result)} summary rows and {len(WINDOWS)*512} parent rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="rerun prediction on P07 data using JAX CPU")
    parser.add_argument("--write", action="store_true", help="publish only the two P08T CSV tables")
    args = parser.parse_args()
    if args.write and not args.replay:
        parser.error("--write needs --replay")
    records = score(*predict()) if args.replay else read("p08_timing_parents")
    result = summarize(records)
    if args.write:
        write("p08_timing_parents", records)
        write("p08_timing", result)
        result = summarize(read("p08_timing_parents"))
    verify(result)
