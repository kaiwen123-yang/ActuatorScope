"""AS-009MG. Independent solver checks from training inputs and synthetic targets.
Run on CPU with JAX_ENABLE_X64=1. Only --write saves results/mm_gradients.csv.
"""
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat

import joint_dynamics as original
import mm_physics as physics
import mm_train as train

ROOT = Path(__file__).resolve().parents[1]
SEED = 841591
BLOCKS = dict(prior=slice(0, 15), precision=slice(15, 27),
              regularizer=slice(27, 42), damping=slice(42, 57))


def record(rows, test, case, actual, target, rtol=1e-8, atol=1e-9, direction=-1, step=0.):
    a, b = np.asarray(actual).ravel(), np.asarray(target).ravel()
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    norm = max(np.linalg.norm(a), np.linalg.norm(b))
    diff = np.linalg.norm(a-b)
    rows.append(dict(test=test, case=case, direction=direction, elements=a.size,
                     step=step, value_norm=np.linalg.norm(a),
                     reference_norm=np.linalg.norm(b), max_abs=np.max(np.abs(a-b)),
                     l2_error=diff, relative_l2=diff/norm if norm else 0.,
                     rtol=rtol, atol=atol, passed=int(diff <= atol + rtol*norm)))


def projected_info(r, jac):
    """Independent ridge projection on the other 14 columns via augmented SVD."""
    A = np.asarray(jac) / (1+(np.asarray(r)[:, None]/3)**2)**.25
    partial = []
    for k in range(15):
        other = np.delete(A, k, axis=1)
        x = np.vstack((other, .1*np.eye(14)))
        y = np.r_[A[:, k], np.zeros(14)]
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        partial.append(np.sum((y-x@coef)**2))
    d = np.array(partial)
    return np.stack((d/(1+d), np.log1p(d), np.log1p((A*A).sum(0))))


def explicit_solve(z, residual, jac, info, head, mode):
    """Reference using the increment objective rather than the normal matrix."""
    width = 11 if mode == "nores" else 15
    conf = np.full(15, .5) if mode == "noinfo" else np.asarray(info)
    center = np.tanh(head[:15])*np.array([.25]*8+[0., .4, .25]+[1.]*4)*(1.25-.5*conf)
    center[width:] = 0.
    knobs = np.tanh(head[15:]) if mode != "noadapt" else np.zeros(42)
    weight = np.exp(1.25*knobs[:12])
    precision = np.array([weight[2*(t//8)+k] for t in range(48) for k in range(2)])
    reg = .5*np.exp(1.4*(.5-conf)+1.6*knobs[12:27])
    damp = .75*np.exp(.7*(.5-conf)+1.6*knobs[27:])
    root = np.sqrt(precision / np.sqrt(1+(residual/3.)**2))
    x = np.vstack((root[:, None]*jac[:, :width], np.diag(np.sqrt(reg[:width])),
                   np.diag(np.sqrt(damp[:width]))))
    y = np.r_[root*residual, (np.sqrt(reg)*(z-center))[:width], np.zeros(width)]
    inc = np.linalg.lstsq(x, y, rcond=None)[0]
    estimate = np.zeros(15)
    estimate[:width] = z[:width]-1.8*np.tanh(inc/1.8)
    result = np.clip(estimate, [-3.]*8+[-1.48, -2.3, -2.2]+[-1.5]*4,
                     [3.]*8+[2.8, 3., 2.8]+[1.5]*4)
    return result, center, reg, damp, precision


def loss(head, z, r, J, info, h, p, mode):
    fitted = train.solve_one(z, r, J, info, head, mode)[0]
    angles = physics.forecast(fitted, h, p)[0]
    # No target from the simulator. Use a fixed synthetic angle curve.
    target = .65*p+.012*j.sin(j.arange(200)/29.-1.)
    err = 100*(angles-target)
    def robust(v):
        return j.mean(j.sqrt(1+v*v)-1)
    return robust(err)+2*robust(err[1:]-err[:1])


def step_check(rows, rng):
    old = jax.jit(original.step)
    new = jax.jit(physics.step)
    for k in range(16):
        x = j.asarray(rng.normal(size=9)*[.05, 1., .05, .3, 2., 2., .3, .1, .02])
        matrix = original.transition(j.asarray(rng.uniform(.45, 1.35), dtype=j.float64),
                                     j.asarray(rng.uniform(90., 350.), dtype=j.float64))
        mu = rng.uniform(.7, 1.4)
        # Alternate between small command steps and intentional saturation.
        u = x[0]+[-.015, .015, -.5, .5][k % 4]
        record(rows, "zero_basis_step", str(k), new(x, u, matrix, mu, j.zeros(4)),
               old(x, u, matrix, mu), rtol=1e-12, atol=1e-12)


def main(write):
    if not jax.config.jax_enable_x64 or jax.default_backend() != "cpu" or not __debug__:
        raise RuntimeError("Set JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 and keep Python assertions enabled.")
    rows, rng = [], np.random.default_rng(SEED)
    step_check(rows, rng)
    raw = loadmat(ROOT/"local/mismatch/train_inputs.mat", variable_names=["past", "stress", "plan"])
    assert raw["plan"].shape == (200, 768, 9)
    head_module = train.AdaptiveHead()
    init = head_module.init(jax.random.key(SEED), j.zeros((1, 11)), j.zeros((1, 15)),
                            j.zeros((1, 96)), *[j.zeros((1, 15))]*3, j.asarray(0))
    apply = jax.jit(head_module.apply)
    prepare = jax.jit(physics.prepare)
    narrow = jax.jit(train.ident_info)
    solver = jax.jit(train.solve_one)
    objective = jax.jit(loss)
    backward = jax.jit(jax.grad(loss))
    old_forecast = jax.jit(original.estimate)
    new_forecast = jax.jit(physics.forecast)
    wide2 = jax.jit(physics.fixed)
    assert all(train.code(key) == i for i, key in enumerate(("full", "noinfo", "nores", "noadapt")))
    # One weak and one strong parent. Both source settings and both starts, member A.
    for col in (0, 2, 4, 6, 16, 18, 20, 22):
        assert (abs(raw["past"][-1, 0, col]) > .2) == (col >= 16)
        p = j.asarray(raw["plan"][(np.arange(200)//17)*17, col].T, dtype=j.float64)
        assert p.shape == (9, 200)
        for channel in ("past", "stress"):
            case = f"{channel}_train_{col+1}"
            h = j.asarray(raw[channel][-120:, :6, col], dtype=j.float64)
            prep = prepare(h)
            z, r, J, conf, unique, total = prep
            assert J.shape == (96, 15) and J.dtype == j.float64
            assert np.all(np.asarray(z[11:]) == 0.)
            np_ref = projected_info(r, J)
            record(rows, "conditioned_information", case, j.stack(prep[3:]), np_ref)
            batched = tuple(v[None] for v in prep)
            narrow_values = narrow(batched, j.asarray(2))
            restricted = J.at[:, 11:].set(0.)
            narrow_info = j.stack(narrow_values)[:, 0]
            record(rows, "nores_information", case, narrow_info, projected_info(r, restricted))
            # Test actual masking, not merely the numerical value of a disabled feature.
            rng_head = rng.normal(0, .15, 57)
            vector = j.asarray(rng_head)
            enc = j.asarray(rng.normal(size=(1, 11)))
            aux = j.stack([conf, unique, total])
            def run_head(mode, features):
                return apply(init, enc, z[None], r[None], *features[:, None], j.asarray(mode))
            alt = j.asarray(rng.normal(size=(3, 15)))
            record(rows, "noinfo_head_invariance", case, run_head(1, aux), run_head(1, alt), 0., 0.)
            record(rows, "nores_head_invariance", case, run_head(2, narrow_info),
                   run_head(2, narrow_info.at[:, 11:].set(alt[:, 11:])), 0., 0.)
            assert np.linalg.norm(run_head(0, aux)-run_head(0, alt)) > 1e-10
            neutral = solver(z, r, J, conf, j.zeros(57), j.asarray(1))[0]
            record(rows, "neutral_wide2", case, neutral, wide2(z, h))
            for name in ("full", "noinfo", "nores", "noadapt"):
                mode = j.asarray(train.code(name))
                info = narrow_info[0] if name == "nores" else conf
                fit, prior, reg, damp, precision = solver(z, r, J, info, vector, mode)
                assert prior[8] == 0.
                ref = explicit_solve(*map(np.asarray, (z, r, J, info, vector)), name)
                record(rows, name+"_svd_solution", case, fit, ref[0])
                record(rows, name+"_weights", case, j.concatenate((prior, reg, damp, precision)),
                       np.concatenate(ref[1:]), rtol=1e-12, atol=1e-12)
                args = (z, r, J, info, h, p, mode)
                grad = np.asarray(backward(vector, *args))
                assert grad.dtype == np.float64 and np.isfinite(grad).all()
                inactive = [8]
                if name == "noinfo":
                    alt_fit = solver(z, r, J, 1-conf, vector, mode)[0]
                    record(rows, "noinfo_solve_invariance", case, fit, alt_fit, 0., 0.)
                if name == "nores":
                    inactive.extend(k+off for off in (0, 27, 42) for k in range(11, 15))
                    assert np.all(np.asarray(fit[11:]) == 0.)
                    changed = J.at[:, 11:].set(-10*J[:, 11:]+2)
                    alt_fit = solver(z, r, changed, info, vector, mode)[0]
                    record(rows, "nores_solve_invariance", case, fit, alt_fit, 0., 0.)
                    y, state, _ = new_forecast(fit, h, p)
                    original_y, original_state = old_forecast(fit[:11], h, p)
                    record(rows, "nores_trajectory", case, y, original_y, 1e-10, 1e-11)
                    record(rows, "nores_state", case, state, original_state, 1e-10, 1e-11)
                if name == "noadapt":
                    inactive.extend(range(15, 57))
                    alt_fit = solver(z, r, J, info, vector.at[15:].add(3.), mode)[0]
                    record(rows, "noadapt_invariance", case, fit, alt_fit, 0., 0.)
                    assert np.all(np.asarray(precision) == 1.)
                record(rows, name+"_inactive_gradient", case, grad[inactive], np.zeros(len(inactive)), 0., 0.)
                if name != "full":
                    continue
                for part, sl in BLOCKS.items():
                    assert np.linalg.norm(grad[sl]) > 1e-12
                    for d in range(2):
                        direction = np.zeros(57)
                        direction[sl] = rng.normal(size=direction[sl].size)
                        direction /= np.linalg.norm(direction)
                        for eps in (1e-6, 1e-5):
                            diff = (objective(vector+eps*direction, *args) -
                                    objective(vector-eps*direction, *args))/(2*eps)
                            record(rows, "direction_"+part, case, grad@direction, diff,
                                   1e-4, 1e-7, d, eps)
    for key in dict.fromkeys(r["test"] for r in rows):
        group = [r for r in rows if r["test"] == key]
        print(key, len(group), "max rel", max(r["relative_l2"] for r in group),
              "max abs", max(r["max_abs"] for r in group))
    failures = [r for r in rows if not r["passed"]]
    if write:
        with (ROOT/"results/mm_gradients.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)-len(failures)}/{len(rows)} checks passed")
    if failures:
        raise SystemExit(f"First failure: {failures[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save results/mm_gradients.csv")
    main(parser.parse_args().write)
