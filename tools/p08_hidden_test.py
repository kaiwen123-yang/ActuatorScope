"""AS-P08H. Matched inputs, different plant limits. No device communication."""
import argparse
from hashlib import sha256

import numpy as np
from scipy.io import loadmat
from p08_predict import DATA, OUT, records, csv_bytes, checked, digest
from p08_score import require, effects, rms, publish

LOCK = OUT/"p08_hidden_lock.csv"
CACHE = DATA/"h_prediction.npz"


def inputs():
    rows = records(OUT/"p08_hidden.csv")
    x = loadmat(DATA/"h_inputs.mat")
    h = checked(x["past"], rows, "past")[:, :6, -120:].transpose(0, 2, 1)
    u = checked(x["plans"], rows, "plans")
    r = checked(x["ref"], rows, "reference")
    require(h.shape == (256, 120, 6) and u.shape == (256, 7, 200), "inputs")
    for col in ("parent_id", "member", "command_sha256", "reference_sha256", "plans_sha256"):
        require([r[col] for r in rows[:128]] == [r[col] for r in rows[128:]], col)
    require([r["firmware"] for r in rows] == ["base"]*128 + ["limit80"]*128, "ordering")
    np.testing.assert_array_equal(u[:128], u[128:])
    np.testing.assert_array_equal(r[:128], r[128:])
    match = np.all(h[:128] == h[128:], axis=(1, 2))
    return rows, h, u, match


def predict(write):
    import p08_world as wm
    _, h, u, match = inputs()
    # Candidates frozen in P08M: 1 ms, nominal or 2.4 N m, no true limit input.
    ys, fits = [], []
    for sl in (slice(128), slice(128, 256)):
        belief = wm.observe(h[sl])
        ys.append(wm.imagine(belief, u[sl])[:, [0, 3]])
        fits.append(belief.score[:, 0, [0, 3]])
    q, fit = np.concatenate(ys), np.concatenate(fits)
    for v in (q, fit):
        np.testing.assert_array_equal(v[:128][match], v[128:][match])
    assert np.isfinite(q).all() and np.isfinite(fit).all()
    if not CACHE.exists():
        np.savez(CACHE, predictions=q, scores=fit)
    lock = csv_bytes([dict(rows=len(h), matched=int(match.sum()), q_sha256=digest(q),
                           scores_sha256=digest(fit))])
    if write and not LOCK.exists():
        LOCK.write_bytes(lock)
    require(LOCK.read_bytes().replace(b"\r\n", b"\n") == lock, "prediction lock")
    print(int(match.sum()), "identical decision inputs, lock", sha256(lock).hexdigest())


def replay():
    rows, _, _, match = inputs()
    row = records(LOCK)[0]
    with np.load(CACHE) as saved:
        v, fit = saved["predictions"], saved["scores"]
    require(digest(v) == row["q_sha256"] and digest(fit) == row["scores_sha256"], "cache")
    observed = checked(loadmat(DATA/"h_labels.mat")["q"], rows, "q")
    truth = 1000*effects(observed.astype(float))
    bank = 1000*(v[:, :, 1:].astype(float)-v[:, :, :1].astype(float))
    half = rms(truth[:128]-truth[128:])/2
    pred_half = rms(bank[:, 0]-bank[:, 1])/2
    center = bank.mean(1)
    point = bank[np.arange(256), fit.argmin(1)]
    mean_error = lambda p: rms(p-truth).reshape(2, 128, 6).mean(0)
    e, point_e = mean_error(center), mean_error(point)
    for err in (e, point_e):
        require((err[match] >= half[match]-1e-10).all(), "triangle inequality")
    pairs = []
    for i, meta in enumerate(rows[:128]):
        for j, mult in enumerate([1, -1, 3, -3, 5, -5]):
            pairs.append(dict(parent=meta["parent_id"], member=meta["member"],
                              multiplier=mult, same=int(match[i]), half_gap=half[i, j],
                              half_pred_a=pred_half[i, j], half_pred_b=pred_half[i+128, j],
                              mean_point=point_e[i, j], mean_center=e[i, j]))
    return pairs


def summarize(rows):
    require(len(rows) == 768, "pairs")
    summary = []
    for mult in (1, 3, 5):
        all_rows = [r for r in rows if abs(int(r["multiplier"])) == mult]
        matched = [r for r in all_rows if int(r["same"])]
        require(len(all_rows) == 256 and len(matched) > 0, "matched counts")
        read = lambda name: np.array([float(r[name]) for r in matched])
        a, b = read("half_gap"), read("half_pred_a")
        np.testing.assert_array_equal(b, read("half_pred_b"))
        require(all(np.all(read(k)+1e-7 >= a) for k in ("mean_point", "mean_center")), "lower bound")
        # 1e-6 mrad removes only numerical ties. This is not a metrology threshold.
        summary.append(dict(multiplier=mult, matched_parents=len(set(r["parent"] for r in matched)),
                            all_rows=len(all_rows), matched_rows=len(a),
                            nonzero=int((a > 1e-6).sum()), separation=2*a.mean(),
                            lower_matched=a.mean(), lower_all=a.sum()/len(all_rows),
                            half_p95=np.quantile(a, .95), mean_point=read("mean_point").mean(),
                            mean_center=read("mean_center").mean(), mean_pred_half=b.mean(),
                            underestimates=int((b+1e-6 < a).sum()),
                            predicted_zero_actual_nonzero=int(((b <= 1e-6) & (a > 1e-6)).sum())))
    return summary


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    group = arg.add_mutually_exclusive_group()
    group.add_argument("--predict", action="store_true")
    group.add_argument("--replay", action="store_true")
    arg.add_argument("--write", action="store_true")
    opt = arg.parse_args()
    if opt.predict:
        return predict(opt.write)
    require(not opt.write or opt.replay, "replay required")
    if opt.replay:
        publish("hidden_pairs", replay(), opt.write)
    table = summarize(records(OUT/"p08_hidden_pairs.csv"))
    publish("hidden_summary", table, opt.write)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
