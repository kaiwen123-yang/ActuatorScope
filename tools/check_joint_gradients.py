"""AS-010JV. CPU x64 derivative checks from training inputs and synthetic probes.

Run from the repository root with JAX_PLATFORMS=cpu JAX_ENABLE_X64=1.
Use --write to store results/joint_gradients.csv. No response labels are read.
"""
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat

import joint_dynamics as dyn

ROOT = Path(__file__).resolve().parents[1]
SEED = 831156
EPS = 1e-6


def independent_table():
    """Advance ten unit vectors at all 2,135 knots by explicit RK4 stages.

    Only the linear block is verified here. Four PI updates over 1 ms,
    four RK4 steps per update, constant demand, friction and gap correction.
    """
    ratio = np.linspace(.35, 1.55, 61)[:, None, None]
    hz = np.arange(60., 401., 10.)[None, :, None]
    x = np.broadcast_to(np.eye(10)[:6], (61, 35, 6, 10)).copy()
    inner, demand, friction, offset = np.eye(10)[6:]
    dt = .001/16

    def rate(y, volts):
        a, v, q, w, current, sensor = np.moveaxis(y, 2, 0)
        shaft = 160*(a-q) + .28*(v-w) - offset
        return np.stack((v, (.5994*current-friction-shaft)/.0008766, w, shaft/(.006*ratio),
                         (volts-.2975*current-.5994*v)/.000338, (current-sensor)/.00008), axis=2)

    for _ in range(4):
        error = 2*np.pi*hz*(demand-x[:, :, 5])
        volts = inner + .000338*error
        inner = inner + .00025*.2975*error
        for _ in range(4):
            a = rate(x, volts)
            b = rate(x + dt/2*a, volts)
            c = rate(x + dt/2*b, volts)
            d = rate(x + dt*c, volts)
            x += dt/6 * (a+2*b+2*c+d)
    return np.concatenate((x, inner[:, :, None]), axis=2)


def scalar_loss(z, history, plans, target):
    """Angle and action terms only, with two full differentiable GN iterations."""
    fitted = dyn.refine(z, history, iterations=2)
    angles = dyn.estimate(fitted, history, plans)[0]
    e = 100*(angles-target)
    def rho(r):
        return j.mean(j.sqrt(1+r*r)-1.)
    return rho(e) + 2*rho(e[1:]-e[:1])


@jax.jit
def prefix_test(z, h, p, k):
    """Differentiate a branch prefix w.r.t. independent pre-hold plan samples."""
    fitted = dyn.refine(z, h, iterations=2)
    hold = j.arange(200)//17*17
    def readout(raw):
        angle = dyn.estimate(fitted, h, raw[:, hold])[0]
        return j.where(j.arange(200) < k, angle[0], 0.).sum()
    return jax.grad(readout)(p)


def difference(fn, z, u, eps):
    return (np.asarray(fn(z+eps*u))-np.asarray(fn(z-eps*u)))/(2*eps)


def main(write):
    if not jax.config.jax_enable_x64 or jax.default_backend() != "cpu" or not __debug__:
        raise RuntimeError("Use CPU and JAX_ENABLE_X64=1 with assertions enabled.")
    rows = []

    def record(test, case, direction, eps, analytic, reference, rtol, atol, diagnostic=False):
        a, b = np.asarray(analytic).ravel(), np.asarray(reference).ravel()
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        diff = np.linalg.norm(a-b)
        scale = max(np.linalg.norm(a), np.linalg.norm(b))
        peak = np.max(np.abs(a-b))
        status = "diagnostic" if diagnostic else ("pass" if diff <= atol+rtol*scale else "fail")
        rows.append(dict(test=test, case=case, direction=direction, step=eps, elements=a.size,
                         value_norm=np.linalg.norm(a), reference_norm=np.linalg.norm(b),
                         max_abs=peak, l2_error=diff, relative_l2=diff/scale if scale else 0.,
                         rtol=rtol, atol=atol, status=status))

    table = independent_table()
    assert table.shape == (61, 35, 7, 10) == dyn.TABLE.shape
    # Stored production coefficients are float32 even in x64 mode.
    record("linear_table", "all_knots", -1, 0, dyn.TABLE.astype(float), table, 1e-7, 0.)
    np.testing.assert_allclose(dyn.TABLE, table, rtol=1e-7, atol=1e-12)
    rng = np.random.default_rng(SEED)
    for trial in range(4):
        ix, iy = rng.integers([0, 0], [60, 34])
        dx, dy = rng.uniform(.1, .9, 2)
        ratio = j.asarray(.35+.02*(ix+dx), dtype=j.float64)
        hz = j.asarray(60+10*(iy+dy), dtype=j.float64)
        mat = sum(table[ix+a, iy+b]*u*v for a, u in enumerate([1-dx, dx])
                  for b, v in enumerate([1-dy, dy]))
        got = dyn.transition(ratio, hz)
        assert got.dtype == j.float64
        probe = rng.normal(size=10)
        record("one_ms_map", "interior", trial, 0., got@probe, mat@probe, 2e-7, 1e-8)

    data = loadmat(ROOT/"data/raw/continuous_v3/train/signals.mat", variable_names=["past", "stress"])
    plan = loadmat(ROOT/"local/new_conditions/train_held.mat", variable_names=["plan"])["plan"]
    assert plan.shape == (200, 768, 5) and dyn.D == 11 and dyn.START == 72
    jacobian = jax.jit(jax.jacfwd(dyn.residual))
    residual = jax.jit(dyn.residual)
    grad = jax.jit(jax.grad(scalar_loss))
    objective = jax.jit(scalar_loss)
    for col in (0, 6, 192, 198):
        # The four train columns cross weak/strong commands and rest/motion.
        p = j.asarray(plan[:, col, :].T, dtype=j.float64)
        assert p.shape == (5, 200) and np.array_equal(p, p[:, j.arange(200)//17*17])
        # Synthetic angle target, independent of the tested observer and plan perturbations.
        target = .7*p + .01*j.sin(j.arange(200)/35.)
        for field in ("past", "stress"):
            case = f"{field}_train_{col+1}"
            h = j.asarray(data[field][-120:, :6, col], dtype=j.float64)
            # At z=0 both parameter coordinates lie on interpolation knots.
            # A centered finite difference there need not match the one-sided AD rule.
            origin = j.zeros(dyn.D, dtype=j.float64)
            J0 = jacobian(origin, h)
            value0 = residual(origin, h)
            for d in (8, 10):
                unit = np.eye(dyn.D)[d]
                fd = difference(lambda x: residual(x, h), origin, unit, EPS)
                record("knot_residual", case, d, EPS, J0[:, d], fd, 1e-5, 1e-8, diagnostic=True)
                for label, side in (("left", -1.), ("right", 1.)):
                    slope = (residual(origin+side*EPS*unit, h) - value0)/(side*EPS)
                    record("knot_"+label, case, d, side*EPS, J0[:, d], slope,
                           1e-5, 1e-8, diagnostic=True)
            z = rng.uniform(-.20, .20, dyn.D)
            z[[8, 10]] = [.19, -.21]  # ratio .8213, 196.35 Hz, both inside cells
            z = j.asarray(z, dtype=j.float64)
            J = jacobian(z, h)
            g = grad(z, h, p, target)
            assert J.dtype == g.dtype == j.float64 and J.shape == (96, dyn.D)
            assert np.isfinite(g).all() and np.linalg.norm(g) > 1e-10
            tail = np.asarray(h[dyn.START:])
            excluded = (np.arange(48) < np.rint(tail[:, 3]*1000)) | (tail[:, 4] != 0)
            assert np.all(np.asarray(J).reshape(48, 2, dyn.D)[excluded] == 0)
            for d in range(4):
                u = rng.normal(size=dyn.D)
                u /= np.linalg.norm(u)
                fd = difference(lambda x: residual(x, h), z, u, EPS)
                record("residual_jacobian", case, d, EPS, J@u, fd, 1e-5, 1e-8)
                slope = difference(lambda x: objective(x, h, p, target), z, u, EPS)
                record("two_gn_angle", case, d, EPS, g@u, slope, 1e-4, 1e-7)
            for k in (1, 20, 50, 100, 200):
                dp = np.asarray(prefix_test(z, h, p, k))
                assert np.isfinite(dp).all() and dp.shape == p.shape
                allowed = np.zeros_like(dp, dtype=bool)
                allowed[0, :k-1:17] = True
                if k >= 100:
                    assert np.linalg.norm(dp[allowed]) > 1e-12
                record("forbidden_plan_gradient", case, k, 0., dp[~allowed], np.zeros_like(dp[~allowed]), 0., 0.)
    for name in dict.fromkeys(r["test"] for r in rows):
        group = [r for r in rows if r["test"] == name]
        print(name, len(group), "max relative L2", max(r["relative_l2"] for r in group),
              "max abs", max(r["max_abs"] for r in group),
              "failed", sum(r["status"] == "fail" for r in group))
    if write:
        with (ROOT/"results/joint_gradients.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    bad = [r for r in rows if r["status"] == "fail"]
    if bad:
        raise SystemExit(f"{len(bad)} derivative checks did not meet tolerance: {bad[:2]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write results/joint_gradients.csv")
    main(parser.parse_args().write)
