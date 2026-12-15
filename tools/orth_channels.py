"""AS-010OC exploratory post-score intervention on the three calibration precisions."""
from hashlib import sha256
import numpy as np
from flax import serialization
import jax
import jax.numpy as j
import orth_train as tr
from orth_freeze import inputs, calibration, batches
import mm_train as mm
import score_orth as sc
import score_feedback as fb
from feedback_predict import feedback, GAINS

CHANNELS = ("inertia", "friction", "current")
MODELS = ("both", "muonly", "decision")


def run():
    assert jax.default_backend() == "gpu" and jax.config.jax_default_matmul_precision == "highest"
    h, plans, target = inputs()
    cal, _ = calibration("active")
    ref = np.tile(target, (2, 1)).astype("f")
    prep = mm.prepare(h)
    project = tr.projectors(prep)
    init, net = tr.network("query")
    template = init(jax.random.key(0), h[:1])
    forward = jax.jit(net)
    loop = jax.jit(jax.vmap(feedback, in_axes=(0, 0, 0, None)))
    rows, _, index, check, stop = sc.inputs()
    np.testing.assert_array_equal(target, check)
    seen = index[:, :4].reshape(48, -1)
    novel = index[:, 4:].reshape(48, -1)
    q, mu = sc.labels(rows, stop)
    qfb = fb.labels([r for r in sc.csv_rows("feedback_manifest.csv") if r["split"] == "confirm"], target)
    costs = [1000 * sc.rms(y.astype(float)-target[:, None]) for y in (q, qfb)]
    weights = sc.bootstrap()
    summaries, effects, receipts = [], [], []

    def reduce(a, ix):
        return a[:, ix].mean(-1)

    for name in MODELS:
        level = tr.factors(name)[0]
        results = []
        for seed in tr.SEEDS:
            path = tr.WEIGHTS / f"{name}_{seed}.msgpack"
            buf = path.read_bytes()
            with np.load(path.with_suffix(".npz")) as info:
                assert sha256(buf).hexdigest() == str(info["sha"])
            w = serialization.from_bytes(template, buf)

            def predict(obs, plan, r, calibration, *features):
                y, est, _, z, _ = forward(w, obs, features, plan, None, calibration)
                ctrl = loop(z, obs, r, j.asarray(GAINS))[0]
                return y, est, ctrl

            cells = []
            for code in range(8):
                mask = np.array([(code >> i) & 1 for i in range(3)])
                update = cal * np.tile(mask, 2).astype("f")
                y, est, ctrl = batches(predict, h, plans, ref, update, *prep, project[:, level])
                assert np.isfinite(y).all() and np.isfinite(ctrl).all() and np.isfinite(est).all()
                np.testing.assert_array_equal(ctrl[:, 1], y[:, 0])
                muhat = est[:, 6].reshape(2, -1)
                metrics = [reduce(abs(muhat-mu), seen)]
                receipt = dict(model=name, seed=seed, mask=code, estimate_sha=sc.digest(est, "<f4"))
                for key, pred, truth, cost in zip(("plans", "gains"), (y, ctrl), (q, qfb), costs):
                    pred = pred.reshape(2, *truth.shape).astype(float)
                    pick = sc.rms(pred-target[None, :, None]).argmin(-1)
                    receipt[key+"_sha"] = sc.digest(pred, "<f4")
                    receipt[key+"_choice_sha"] = sc.digest(pick, "<i8")
                    err = 1000 * sc.rms(pred-truth[None]).mean(-1)
                    regret = cost[np.arange(len(target)), pick]-cost.min(-1)
                    metrics.extend((reduce(err, novel), reduce(regret, novel)))
                    if code == 0 or (code == 7 and name == "both"):
                        root = sc.DATA if key == "plans" else fb.BASE
                        with np.load(root/("pred" if code == 0 else "active")/f"{name}_{seed}.npz") as stored:
                            np.testing.assert_array_equal(pick, stored["choice"])
                            np.testing.assert_allclose(pred, stored["qhat"], rtol=0, atol=1e-6)
                receipts.append(receipt)
                cells.append(np.stack(metrics, axis=1))
            results.append(cells)
            print(name, seed, "8/8", flush=True)
        values = np.mean(results, axis=0)
        for v, view in enumerate(sc.VIEWS):
            for k, metric in enumerate(("mu_seen", "q_novel", "regret_novel", "fb_q_novel", "fb_regret_novel")):
                field = dict(model=name, view=view, metric=metric, parents=48)
                data = values[:, v, k]
                for code, a in enumerate(data):
                    diff = a-data[0]
                    lo, hi = np.quantile(weights@diff, [.025, .975])
                    summaries.append(dict(**field, mask=code, mean=a.mean(), delta=diff.mean(), lo=lo, hi=hi))
                for i, channel in enumerate(CHANNELS):
                    bit = 1 << i
                    diff = np.mean([data[b+bit]-data[b] for b in range(8) if not b & bit], axis=0)
                    lo, hi = np.quantile(weights@diff, [.025, .975])
                    effects.append(dict(**field, channel=channel, delta=diff.mean(), lo=lo, hi=hi))
    for suffix, table in (("", summaries), ("_effects", effects), ("_checks", receipts)):
        tr.ck.write_rows("orth_channels"+suffix+".csv", table)


if __name__ == "__main__":
    run()
