"""AS-P08W. State estimation, action-conditioned rollout and correction, simulation only.

One system state per input row and hypothesis. The row never mixes branches
until all states for that hypothesis have been propagated. Angles are radians.
"""
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
if __package__:
    from . import mm_physics as dyn
else:
    import mm_physics as dyn

d = dyn.d
MODES = np.array([(28, 2.835, 0), (24, 2.835, 0), (32, 2.835, 0),
                  (28, 2.4, 0), (28, 2.835, 1)], np.float32)
DELAYS = (1, 2, 3)


class Belief(NamedTuple):
    history: np.ndarray     # [batch,120 + newly received slots,6]
    z: np.ndarray           # [batch,delay,mode,15] anchor, parameters and corrections
    score: np.ndarray       # [batch,delay,mode] regularized average past misfit
    state: np.ndarray       # [batch,delay,mode,9] propagated state at the new cut


def step(x, u, matrix, mu, c, mode):
    # Same discretization as mm_physics.step. Only the servo law changes.
    kp, limit, conditional = mode
    a, v, q, w, _, _, _, integral, mem = x
    e = u - a
    raw = kp*e - .65*v + integral
    sat = j.clip(raw, -limit, limit)

    def predict(pos):
        fr, gap = dyn.loads(*pos, mem, mu, c)
        return matrix @ j.concatenate((x[:7], j.stack([sat/.5994, fr, gap])))

    half = .5*(predict(x[:4])[:4] + x[:4])
    mem1 = d.friction_step(half[1], mem, mu, d.DT)
    rate = j.where(conditional > 0, 85*e*((raw-sat)*e <= 0), 85*e + 18*(sat-raw))
    return j.concatenate((predict(half), j.stack([integral + d.DT*rate, mem1])))


def trace(z, h, mode):
    x0, theta = d.decode(z[:11], h)
    matrix = d.transition(theta[0], theta[2])

    def advance(x, u):
        return step(x, u, matrix, theta[1], z[11:], mode), x[j.array([0, 5])]

    end, y = jax.lax.scan(advance, x0, h[d.START-1:-1, 0])
    obs = h[d.START:]
    tick = j.arange(len(obs)) - j.rint(1000*obs[:, 3]).astype(int)
    keep = (tick >= 0) & (obs[:, 4] == 0)
    r = (y[j.maximum(0, tick)] - obs[:, j.array([1, 5])])/j.array([.0006, .08])
    return j.where(keep[:, None], r, 0.).ravel(), end, 2*keep.sum()


def refine(z, h, mode):
    def objective(v):
        r = trace(v, h, mode)[0]
        return r, r
    jac, r = jax.jacfwd(objective, has_aux=True)(z)
    return dyn.solve(z, r, jac, j.zeros(15), j.ones_like(r), j.full(15, .5),
                     j.full(15, .75), j.ones(15))


def assimilate(z, h, mode):
    z = refine(z, h, mode)
    r, x, n = trace(z, h, mode)
    score = (18*j.sum(j.sqrt(1+(r/3)**2)-1) + .5*j.vdot(z, z))/n
    return z, score, x


def shifted(h, delay):
    # The existing solvers read u[k-1]. Shift that queue by another delay-1.
    return h.at[:, 0].set(h[j.maximum(0, j.arange(len(h)) + 1 - delay), 0])


def start(h, modes=MODES):
    def one_delay(delay):
        g = shifted(h, delay)
        z = j.pad(d.refine(j.zeros(11), g, 1), (0, 4))
        return jax.vmap(assimilate, in_axes=(None, None, 0))(z, g, j.asarray(modes))
    return jax.vmap(one_delay)(j.asarray(DELAYS))


def correct(h, previous, modes=MODES):
    def one_delay(delay, zs):
        return jax.vmap(assimilate, in_axes=(0, None, 0))(
            zs, shifted(h, delay), j.asarray(modes))
    return jax.vmap(one_delay)(j.asarray(DELAYS), previous)


def rollout(h, zs, states, commands, modes=MODES):
    def one_delay(delay, estimates, xs):
        def one_mode(z, x, mode):
            _, theta = d.decode(z[:11], h)
            matrix = d.transition(theta[0], theta[2])
            def branch(u):
                queue = j.concatenate([h[-3:, 0], u])
                inputs = queue[j.arange(len(u))+3-delay]
                def advance(a, request):
                    b = step(a, request, matrix, theta[1], z[11:], mode)
                    return b, b[2]
                return jax.lax.scan(advance, x, inputs)[1]
            return jax.vmap(branch)(commands)
        return jax.vmap(one_mode)(estimates, xs, j.asarray(modes))
    return jax.vmap(one_delay)(j.asarray(DELAYS), zs, states)


_start = jax.jit(jax.vmap(start))
_correct = jax.jit(jax.vmap(correct))
_roll = jax.jit(jax.vmap(rollout))


def history_array(history, n):
    h = np.asarray(history, np.float32)
    if (h.ndim != 3 or h.shape[1:] != (n, 6) or not np.isfinite(h).all()
            or np.any(h[:, :, 3] < 0) or not np.isin(h[:, :, 4], [0, 1]).all()):
        raise ValueError("expected [batch,slots,6] with valid ages and repeat flags")
    return h


def observe(history, previous=None):
    """Initialize on the last 120 received slots or append only executed observations."""
    if previous is None:
        h = history_array(history, 120)
        if np.any((h[:, d.START:, 4] == 0).sum(1) < 2):
            raise ValueError("insufficient observations")
        values = _start(h)
    else:
        more = history_array(history, np.shape(history)[1])
        # An empty prefix is the equal-iteration control without new evidence.
        h = np.concatenate((previous.history, more), axis=1)
        values = _correct(h, previous.z)
    arrays = jax.device_get(values)
    if not all(np.isfinite(v).all() for v in arrays):
        raise ArithmeticError("invalid fit")
    return Belief(h.copy(), *arrays)


def imagine(belief, commands):
    """Predict q(t+1) for each planned u(t). Returns [batch,15,plans,time]."""
    u = np.asarray(commands, np.float32)
    if (u.ndim != 3 or u.shape[0] != len(belief.history) or min(u.shape) < 1
            or not np.isfinite(u).all()):
        raise ValueError("expected finite plans [batch,plans,time]")
    y = np.asarray(_roll(belief.history, belief.z, belief.state, u))
    if not np.isfinite(y).all():
        raise ArithmeticError("nonfinite forecast")
    return y.reshape(len(u), -1, *u.shape[1:])


def summarize(prediction, scores):
    """Combine hypotheses *after* paired propagation. Spreads are not confidence bounds."""
    scores = np.asarray(scores, float).reshape(len(prediction), -1)
    weight = np.exp(-.5*(scores-scores.min(1, keepdims=True)))
    weight /= weight.sum(1, keepdims=True)
    y = np.asarray(prediction, float)
    mean = lambda x: np.einsum("nm,nmjt->njt", weight, x)
    q = mean(y)
    contrast = y[:, :, 1:] - y[:, :, :1]
    effect = mean(contrast)
    spread = lambda x, avg: np.sqrt(mean((x-avg[:, None])**2).mean(-1))
    return dict(q=q, effect=effect, weight=weight, action_spread=spread(contrast, effect),
                position_spread=spread(y, q))
