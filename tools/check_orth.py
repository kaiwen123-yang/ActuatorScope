"""Independent CPU checks of local projections and gradients. No response labels.
Run with JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu. --write saves compact summaries.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from flax import serialization
from scipy.special import softmax
from scipy.io import loadmat

import mm_train as mm
import orth_loss
import orth_train as tr

ROOT = Path(__file__).resolve().parents[1]
SEED = 854021
RCOND = 1e-7


def emit(rows, check, mode, view, values, limit=None, ranks=False):
    a = np.asarray(values, dtype=float).ravel()
    assert a.size and np.isfinite(a).all()
    histogram = ""
    if ranks:
        histogram = " ".join(f"{int(r)}={n}" for r, n in zip(*np.unique(a, return_counts=True)))
    passed = "" if limit is None else int(a.max() <= limit)
    rows.append(dict(check=check, mode=mode, view=view, n=len(a), minimum=a.min(), mean=a.mean(),
                     median=np.median(a), p95=np.quantile(a, .95), maximum=a.max(), limit=limit,
                     passed=passed, histogram=histogram))


def norm(matrix):
    return np.linalg.norm(matrix, axis=(-1, -2))


def covariance(a, physical):
    """Subtract the left-singular subspace of all nuisance columns."""
    nuisance = [k for k in range(11) if k not in physical]
    u, s, _ = np.linalg.svd(a[:, :, nuisance], full_matrices=False)
    keep = s > RCOND*s[:, :1]
    basis = u * keep[:, None]
    group = a[:, :, physical+[11, 12, 13, 14]]
    projected = group - basis @ (basis.swapaxes(1, 2) @ group)
    L, R = projected[:, :, :len(physical)], projected[:, :, len(physical):]
    return L.swapaxes(1, 2) @ R, R, keep.sum(1)


def projection_tests(rows, pre, masks, rng):
    r, jac = pre[1:3]
    assert jac.dtype == np.float64 and jac.shape == (1536, 96, 15)
    # All 96-channel rows use the same fixed robust whitening as the preparation.
    a = jac / np.power(1+(r[:, :, None]/3.)**2, .25)
    np.testing.assert_array_equal(masks[:, 0], np.broadcast_to(np.eye(4), masks[:, 0].shape))
    rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    rotated = a.copy()
    rotated[:, :, 11:] = a[:, :, 11:] @ rotation
    # Deterministic packet weights in the admissible range. A diagnostic,
    # not an estimate of the distribution of learned precision.
    raw = np.linspace(-2., 2., 12).reshape(6, 2)
    precision = np.exp(1.25*np.tanh(np.repeat(raw, 8, axis=0))).ravel()
    weighted = a*np.sqrt(precision)[None, :, None]
    for mode, indices in (("muonly", [9]), ("orth", [8, 9, 10])):
        level = 1 if mode == "muonly" else 2
        q = masks[:, level].astype(float)
        # Reconstruct the right nullspace directly by SVD and compare
        # both the implementation's double precision Q and its FP32 export.
        c, resid, nx = covariance(a, indices)
        owner, cross = tr.residual_projector(a, indices)
        _, singular, vh = np.linalg.svd(c, full_matrices=True)
        rank = (singular > RCOND*singular[:, :1]).sum(1)
        null = vh * (np.arange(4) >= rank[:, None])[:, :, None]
        expected = null.swapaxes(1, 2) @ null
        retained = (np.linalg.eigvalsh(q) > .5).sum(1)
        initial = np.linalg.svd(resid, compute_uv=False)
        post = np.linalg.svd(resid @ q, compute_uv=False)
        # Measure post-projection rank at the original scale of the residual block.
        effective = (post > RCOND*initial[:, :1]).sum(1)
        q_rotated, _ = tr.residual_projector(rotated, indices)
        c_weighted = covariance(weighted, indices)[0]
        checks = [
            ("cross_matrix_relative", norm(c-cross)/(norm(c)+1e-10), 1.e-7),
            ("null_projector_f64", norm(owner-expected), 1.e-6),
            ("null_projector_saved", norm(q-expected), 1.e-6),
            ("symmetric", norm(q-q.swapaxes(1, 2)), 1.e-7),
            ("idempotent", norm(q@q-q), 1.e-6),
            ("protected_cross_ratio", norm(c@q)/(norm(c)+1.e-10), 1.e-5),
            ("rank_plus_nullity_error", np.abs(rank+retained-4), 0.),
            ("rotated_basis_error", norm(q_rotated-rotation.T@owner@rotation), 1.e-6),
            ("different_precision_cross_ratio", norm(c_weighted@q)/(norm(c_weighted)+1.e-10), None),
            ("residual_norm_retained", norm(resid@q)/(norm(resid)+1.e-10), None),
        ]
        for view, ix in (("nominal", slice(0, 768)), ("stress", slice(768, None))):
            for key, values, limit in checks:
                emit(rows, key, mode, view, values[ix], limit)
            for key, values in (("nuisance_rank", nx), ("cross_rank", rank),
                                ("projector_dimension", retained), ("projected_residual_rank", effective)):
                emit(rows, key, mode, view, values[ix], ranks=True)


def decision_reference(pred, truth, ref):
    """NumPy value and closed-form derivative w.r.t. predicted trajectories."""
    d = pred-ref[:, None]
    cost = np.sqrt(1e6*np.mean(d*d, axis=-1)+1e-6)
    actual = np.sqrt(1e6*np.mean((truth-ref[:, None])**2, axis=-1)+1e-6)
    gap = actual-actual.min(1, keepdims=True)
    target = softmax(-2*gap, axis=1)
    logp = -2*cost-np.logaddexp.reduce(-2*cost, axis=1, keepdims=True)
    prob = np.exp(logp)
    mean_gap = np.sum(prob*gap, axis=1, keepdims=True)
    value = np.mean(np.sum(target*(np.log(target+1.e-12)-logp), axis=1)+.5*mean_gap[:, 0])
    grad = prob-target + .5*prob*(gap-mean_gap)
    return value, -2.e6*grad[:, :, None]*d/(cost[:, :, None]*len(pred)*pred.shape[-1])


def decision_tests(rows, rng, plans):
    ref = plans[:4, 0].astype(float)
    # Synthetic, near-tied and well-separated alternatives. No stored labels.
    fn = jax.jit(orth_loss.decision)
    value_and_grad = jax.jit(jax.value_and_grad(orth_loss.decision))
    for case, scale in (("near", .0002), ("spread", .008)):
        x = ref[:, None]+scale*rng.normal(size=(4, 9, 200))
        truth = ref[:, None]+scale*rng.normal(size=x.shape)
        value, grad = value_and_grad(x, truth, ref)
        reference, g = decision_reference(x, truth, ref)
        assert grad.dtype == j.float64 and np.linalg.norm(g)>1.e-8
        emit(rows, "loss_value_error", "decision", case, [abs(value-reference)], 1.e-10)
        emit(rows, "loss_gradient_relative", "decision", case,
             [np.linalg.norm(grad-g)/np.linalg.norm(g)], 1.e-9)
        perm = rng.permutation(9)
        alt, changed = value_and_grad(x[:, perm], truth[:, perm], ref)
        emit(rows, "permutation_value_error", "decision", case, [abs(alt-value)], 1.e-10)
        emit(rows, "permutation_gradient_error", "decision", case,
             [np.max(np.abs(changed-grad[:, perm]))], 1.e-9)
        directions = rng.normal(size=(16, *x.shape))
        directions /= np.linalg.norm(directions.reshape(16, -1), axis=1)[:, None, None, None]
        for eps in (1.e-6, 1.e-7):
            errors = []
            for u in directions:
                fd = (fn(x+eps*u, truth, ref)-fn(x-eps*u, truth, ref))/(2*eps)
                ad = np.sum(np.asarray(grad)*u)
                errors.append(abs(float(fd)-ad))
            emit(rows, f"direction_error_{eps:g}", "decision", case, errors, 1.e-6)


def causal_tests(rows, prep, masks, h, p):
    # Eight old training histories, both observation profiles. No trained weights.
    choice = [0, 6, 16, 22, 768, 774, 784, 790]
    history = j.asarray(h[choice])
    plan = j.asarray(p[np.array(choice) % len(p)], dtype=j.float64)
    fixed = tuple(j.asarray(x[choice]) for x in prep)
    init, network = tr.network("query")
    w = init(jax.random.key(SEED), history[:1])
    hold = j.arange(200)//17*17

    def prefix(raw, q, length):
        pred, _, _, z, center = network(w, history, (*fixed, q), raw[..., hold], None,
                                        j.zeros((len(history), 6)))
        output = j.where(j.arange(200)<length, pred[:, 0], 0.).sum()
        return output, (pred, z, center)

    backward = jax.jit(jax.value_and_grad(prefix, has_aux=True))
    for level, name in enumerate(("identity", "muonly", "orth")):
        q = j.asarray(masks[choice, level], dtype=j.float64)
        for length in (1, 20, 50, 100, 200):
            (_, (pred, fit, center)), grad = backward(plan, q, length)
            dp = np.asarray(grad)
            assert np.isfinite(dp).all() and np.isfinite(pred).all()
            allowed = np.zeros(dp.shape, bool)
            allowed[:, 0, :length-1:17] = True
            if length >= 100:
                assert np.linalg.norm(dp[allowed]) > 1e-9
            emit(rows, f"forbidden_plan_gradient_{length}", name, "train", np.abs(dp[~allowed]), 0.)
        for label, x in (("prior", center), ("fitted", fit)):
            residual = x[:, 11:]
            leak = residual-j.einsum("bij,bj->bi", q, residual)
            emit(rows, label+"_outside_range", name, "train", np.linalg.norm(leak, axis=1), 1.e-6)


def trained_precision(rows, prep, masks, h, plans):
    """Actual passive modulation from all both checkpoints on training inputs only."""
    with (ROOT/"results/orth_training.csv").open(encoding="utf-8-sig", newline="") as f:
        hashes = {int(r["seed"]): r["weights_sha"] for r in csv.DictReader(f) if r["model"] == "both"}
    init, network = tr.network("query")
    template = init(jax.random.key(0), h[:1])
    _, encode = tr.joint_id.encoder("query")
    module = mm.AdaptiveHead()

    @jax.jit
    def audit(weights, signals, group, p):
        # Reconstruct the passive solve from the actual head. Compare fitted
        # variables to network() so a stale reconstruction cannot pass unnoticed.
        z, r, jac, _, unique, total, q = group
        L = j.log1p(j.expm1(unique))
        c = 1-j.exp(-L)
        o = module.apply(weights[1], encode(weights[0], signals), z, r, c, L,
                         j.log1p(j.expm1(total)), j.asarray(0))
        center, packets, penal, damp = j.split(j.tanh(o), (15, 27, 42), axis=1)
        center = center * j.array([.25]*8+[0., .4, .25]+[1.]*4) * (1.25-.5*c)
        project = lambda b: j.einsum("bij,bj->bi", q, b)
        center = center.at[:, 11:].set(project(center[:, 11:]))
        precision = j.exp(1.25*packets.reshape(-1, 6, 2)).repeat(8, axis=1).reshape(-1, 96)
        reg = .5*j.exp(1.4*(.5-c)+1.6*penal)
        damping = .75*j.exp(.7*(.5-c)+1.6*damp)
        a = jac.at[:, :, 11:].set(jac[:, :, 11:]@q)
        fit = jax.vmap(tr.dyn.solve)(z, r, a, center, precision, reg, damping, j.ones_like(z))
        b = project(fit[:, 11:])
        fit = fit.at[:, 11:].set(b/j.maximum(1., j.max(j.abs(b), axis=1, keepdims=True)/1.5))
        expected = network(weights, signals, group, p, None, j.zeros((len(signals), 6)))[3]
        return precision, j.max(j.abs(expected-fit), axis=1)

    a = prep[2]/(1+(prep[1][:, :, None]/3)**2)**.25
    q = masks[:, 2].astype(float)
    held = plans[..., (np.arange(200)//17)*17]
    for seed in (5101, 5102, 5103):
        name = f"both_{seed}"
        data = (tr.WEIGHTS/(name+".msgpack")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == hashes[seed]
        weights = serialization.from_bytes(template, data)
        precision, error = [], []
        for start in range(0, len(h), 64):
            sl = slice(start, start+64)
            batch = tuple(x[sl] for x in prep)+(q[sl],)
            f, err = audit(weights, h[sl], batch, held[np.arange(start, start+64) % len(held)])
            precision.append(np.asarray(f))
            error.append(np.asarray(err))
        p, err = np.concatenate(precision), np.concatenate(error)
        assert p.shape == (1536, 96) and np.isfinite(p).all() and np.all(p > 0)
        weighted = np.sqrt(p[:, :, None])*a
        current, _, _ = covariance(weighted, [8, 9, 10])
        new_q = tr.residual_projector(weighted, [8, 9, 10])[0]
        remaining = norm(current@q)/(norm(current)+1e-10)
        refit = norm(current@new_q)/(norm(current)+1e-10)
        for view, ix in (("nominal", slice(0, 768)), ("stress", slice(768, None))):
            emit(rows, "replay_fit_error", name, view, err[ix], 1e-7)
            emit(rows, "learned_precision_cross_ratio", name, view, remaining[ix])
            emit(rows, "refitted_projection_cross_ratio", name, view, refit[ix], 1e-5)


def main(write):
    if not jax.config.jax_enable_x64 or jax.default_backend() != "cpu" or not __debug__:
        raise RuntimeError("Use JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu with assertions enabled.")
    x = loadmat(ROOT/"local/mismatch/train_inputs.mat", variable_names=["past", "stress", "plan"])
    h = np.concatenate([x[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")]).astype(float)
    p = x["plan"].transpose(1, 2, 0)
    assert h.shape == (1536, 120, 6) and p.shape == (768, 9, 200)
    prep = mm.prepare(h)
    masks = tr.projectors(prep)
    rows, rng = [], np.random.default_rng(SEED)
    projection_tests(rows, prep, masks, rng)
    decision_tests(rows, rng, p)
    causal_tests(rows, prep, masks, h, p)
    trained_precision(rows, prep, masks, h, p)
    for r in rows:
        print(r["check"], r["mode"], r["view"], r["n"], r["maximum"], r["histogram"])
    if write:
        with (ROOT/"results/orth_gradients.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    failures = [r for r in rows if r["passed"] == 0]
    if failures:
        raise SystemExit(f"{len(failures)} checks failed, first {failures[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write results/orth_gradients.csv")
    main(parser.parse_args().write)
