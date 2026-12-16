"""Offline NumPy checks for causal action differences and a squared-cost bound.

A synthetic scalar response with hand-set saturation, memory and sensitivity
features. No trained parameters, hardware I/O, validation labels or speed claims.
Run from the repository root with python -B tools/p11_fork.py.
"""
from math import ceil
import numpy as np


def sensitivity_attention(history, query, visible, beta=1.0, eps=1e-12):
    """Physical prior alone. Inputs are prewhitened A[i,s,p] and B[...,o,p].

    The final attention slot is null, with zero value. Invisible measurements
    must be excluded before computing the scores, even if their rows are NaNs.
    The caller must construct each query from its own effective prefix.
    """
    a = np.asarray(history, float)
    b = np.asarray(query, float)
    mask = np.asarray(visible, bool)
    if (a.ndim != 3 or b.ndim < 2 or a.shape[2] != b.shape[-1]
            or mask.shape != (len(a),) or eps <= 0 or beta < 0):
        raise ValueError("bad sensitivity inputs")
    a = np.where(mask[:, None, None], a, 0.)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite visible data")
    a /= np.sqrt(np.sum(a*a, axis=(1, 2), keepdims=True) + eps)
    b = b / np.sqrt(np.sum(b*b, axis=(-2, -1), keepdims=True) + eps)
    c = np.sum(np.einsum("...op,isp->...ios", b, a)**2, axis=(-1, -2))
    score = np.where(mask, beta*np.log(eps+c), -np.inf)
    # For a zero physical query, prefer no correction over numerical evidence.
    score = np.concatenate([score, np.zeros((*score.shape[:-1], 1))], axis=-1)
    prob = np.exp(score - np.max(score, axis=-1, keepdims=True))
    return prob / prob.sum(axis=-1, keepdims=True)


def response_features(commands, history, visible, innovation, beta=1.0):
    """Pointwise nonlinear example. The two coordinates are illustrative."""
    x = np.clip(np.asarray(commands, float), -1., 1.)
    query = np.stack([1.-np.abs(x), np.abs(x)], axis=-1)[..., None, :]
    weights = sensitivity_attention(history, query, visible, beta)
    values = np.where(visible, np.asarray(innovation, float), 0.)
    if values.shape != (len(history),) or not np.isfinite(values).all():
        raise ValueError("invalid innovation vector")
    return x*(1. + weights[..., :-1] @ values)


def memory_matrix(n, delay):
    """Output indexed at t sees command samples through index t-delay."""
    if not isinstance(delay, (int, np.integer)) or delay < 0:
        raise ValueError("delay must be a nonnegative integer")
    lag = np.arange(n)[:, None] - np.arange(n) - delay
    return np.where(lag >= 0, .25 * .75**np.maximum(lag, 0), 0.)


def predict(anchor, candidates, anchor_prediction, common_correction,
            history, visible, innovation, delay, beta=1.0):
    """One external anchor held fixed across all menus. Return [candidate,time].

    common_correction is the forecast from past innovations, applied once.
    For the toy law the exact difference equals L diag(s) (u_j-u_0), where
    s is the pointwise secant of the same nonlinear feature for both endpoints.
    The implementation avoids dividing by tiny differences. L can be shared.
    The secant generally depends on the candidate.
    """
    u = np.asarray(anchor, float)
    v = np.asarray(candidates, float)
    base = np.asarray(anchor_prediction, float)
    corr = np.asarray(common_correction, float)
    if (u.ndim != 1 or not u.size or v.ndim != 2 or v.shape[1:] != u.shape
            or base.shape != u.shape or corr.shape != u.shape
            or not all(np.isfinite(a).all() for a in (u, v, base, corr))):
        raise ValueError("invalid plan or anchor")
    phi = response_features(np.vstack([u, v]), history, visible, innovation, beta)
    return base + corr + (phi[1:] - phi[0]) @ memory_matrix(len(u), delay).T


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def gap_bound(e_hat, d_hat, a, d):
    """Bound on the squared tracking-cost gap error, conditional on both radii.

    e_hat = predicted anchor minus reference, d_hat = predicted branch delta.
    a and d bound the respective RMS errors. Output has squared position units.
    """
    a, d = np.asarray(a, float), np.asarray(d, float)
    if any(np.any(r < 0) or not np.isfinite(r).all() for r in (a, d)):
        raise ValueError("finite nonnegative error radii required")
    return 2*a*rms(d_hat) + 2*(rms(e_hat+d_hat)+a)*d + d*d


def joint_multiplier(anchor_ratio, delta_ratio, coverage=.90):
    """Finite-sample split-conformal multiplier. One row per independent parent.

    Inputs are held-out RMS errors divided by positive, previously frozen scales.
    Collapse ALL repeats, times and plans within a parent by a maximum. Coverage
    is marginal for an exchangeable new parent, without conditioning on selection.
    An infinite result means abstain. Shifted firmware needs its own evaluation.
    """
    x, y = np.asarray(anchor_ratio, float), np.asarray(delta_ratio, float)
    if (x.ndim < 1 or y.ndim < 1 or not x.size or not y.size or len(x) != len(y)
            or not 0 < coverage < 1
            or any((r < 0).any() or not np.isfinite(r).all() for r in (x, y))):
        raise ValueError("need nonnegative ratios grouped by parent")
    n = len(x)
    score = np.maximum(x.reshape(n, -1).max(1), y.reshape(n, -1).max(1))
    k = ceil((n+1)*coverage)
    return np.inf if k > n else np.partition(score, k-1)[k-1]


def self_test():
    rng = np.random.default_rng(111216)
    def close(a, b):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0, equal_nan=False)
    n, j = 200, 7
    h = np.eye(2)[[0, 1, 0], None, :]
    visible = np.array([True, True, False])
    r = np.array([.12, -.18, np.nan])
    h[-1] = np.nan
    w = sensitivity_attention(h, np.eye(2)[:, None, :], visible)
    close(w[:, 2], 0.)
    close(w[:, :2], .5*np.eye(2))
    close(sensitivity_attention(h, h[:1], np.zeros(3, bool))[:, -1], 1.)
    u = rng.uniform(-1.4, 1.4, (j, n))
    base, correction = rng.normal(size=(2, n))
    u[2, :83] = u[1, :83]
    u[2, 83], u[1, 83] = .8, -.9
    for delay in (1, 2, 3, 4):
        def run(v):
            return predict(u[0], v, base, correction, h, visible, r, delay)
        y = run(u)
        close(y[0], base+correction)
        close(y[1, :83+delay], y[2, :83+delay])
        np.testing.assert_array_less(.1, abs(y[1, 83+delay]-y[2, 83+delay]))
        close(run(u[[2, 6, 1, 1, 0, 3]]), y[[2, 6, 1, 1, 0, 3]])
        close(run(np.vstack([u, -u]))[:j], y)
        close(run(u[2:3]), y[2:3])
        close(predict(u[0], u, base, correction, np.nan_to_num(h, nan=1e8),
                      visible, np.nan_to_num(r, nan=1e8), delay), y)
        # Reconstruct the pairwise kernel independently for every ordered pair.
        phi = response_features(u, h, visible, r)
        du = u[:, None] - u[None]
        ds = phi[:, None] - phi[None]
        secant = np.divide(ds, du, out=np.zeros_like(ds), where=du != 0)
        close(secant, secant.swapaxes(0, 1))
        delta = (secant*du) @ memory_matrix(n, delay).T
        close(delta, y[:, None]-y[None])
        close(delta, -delta.swapaxes(0, 1))
        close(delta[:, :, None]+delta[None]-delta[:, None, :], 0.)
    # A symmetric pair kernel alone gives antisymmetry but can fail additivity.
    def bad(a, b):
        return (1. + (a-b)**2)*(a-b)
    close(bad(2, 1)+bad(1, 0)-bad(2, 0), -6.)
    # An unconditional relative innovation breaks zero. A single linear kernel
    # cannot reproduce clipping for both amplitudes about a zero anchor.
    close(bad(0, 0)+.25, .25)
    close(np.clip(2., -1, 1)-2*np.clip(1., -1, 1), -1.)
    # Validate the deterministic gap inequality using realized errors only.
    e, de = rng.normal(size=(2, 128, 1, n))
    d, dd = rng.normal(size=(2, 128, j-1, n))
    err = (rms(e+de+d+dd)**2-rms(e+de)**2) - (rms(e+d)**2-rms(e)**2)
    bound = gap_bound(e, d, rms(de), rms(dd))
    np.testing.assert_array_less(np.abs(err), bound+1e-12)
    # Nonnegative scalar collinear inputs attain equality.
    close((1.5+2.25)**2-1.5**2-((1.+2.)**2-1.**2), 3.8125)
    close(gap_bound(np.array([1.]), np.array([2.]), .5, .25), 3.8125)
    close(joint_multiplier(np.arange(19), np.zeros((19, 3))), 17.)
    close(joint_multiplier(np.zeros(19), np.arange(19)[:, None]), 17.)
    close(joint_multiplier(np.zeros(8), np.zeros((8, 5))), np.inf)
    print("PASS: 4 delays, 7 plans, 200 ticks, masked evidence, causal prefixes, "
          "menu invariance, secants, 3 counterexamples, 768 synthetic gap bounds "
          "and joint calibration ranks. No training or device I/O.")


if __name__ == "__main__":
    self_test()
