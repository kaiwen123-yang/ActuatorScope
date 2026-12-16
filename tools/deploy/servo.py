"""L5 synthetic servo. All clocks in ms, angles in mrad. No device calls.

The plant and the observer share a discretization. The held-out constructor
also changes recovery law and asymmetric friction. No L1 or hardware claims.
"""
import numpy as np

try:
    from numba import njit
except ImportError:  # Pure NumPy/Python reference for small checks.
    def njit(**kwargs):
        return lambda f: f


PRE, STEP, H, CYCLES = 600, 17, 200, 24
END = PRE + CYCLES * STEP
N, ROUNDS, ELITE, TOP = 24, 3, 6, 8
# kp, damping, accel limit, filter, delay, integral gain, friction, recovery
BANK = np.array([
    [.0045, .083, .22, .50, 2, 2.e-5, .012, 0],
    [.0036, .079, .16, .36, 4, 4.e-5, .016, 1],
    [.0054, .090, .30, .62, 1, 0.,    .008, 0],
    [.0030, .070, .26, .42, 3, 2.e-5, .018, 1],
    [.0040, .072, .21, .57, 3, 3.e-5, .008, 1],
    [.0056, .082, .20, .46, 1, 4.e-5, .015, 0],
    [.0029, .073, .14, .40, 2, 0.,    .015, 0],
    [.0048, .085, .28, .55, 4, 3.e-5, .012, 1],
])
BASE = np.array([.12, .35])
STATIC = np.array([[.12, .35], [.12, .85], [.12, 1.35], [.0, -.1],
                   [.44, .4], [.44, .95], [.44, 1.5]])
OFF, WEIGHT, STATE, BOTH, RLS = range(5)


def initial(modes):
    if modes not in (1, 4, 8):
        raise ValueError("unsupported bank size")
    x = np.zeros((modes, 11))
    x[:, 9] = 25.
    return x


@njit(cache=True)
def move(x, p, u):
    """Semi-implicit 1 ms integration, filtering the effective delayed command."""
    q, v, z, f = x[0], x[1], x[2], x[3]
    pending = x[3 + int(p[4])]
    x[7], x[6], x[5], x[4] = x[6], x[5], x[4], u
    f += p[3] * (pending - f)
    e = f - q
    raw = p[0] * e - p[1] * v + z
    acc = min(p[2], max(-p[2], raw))
    dz = p[5] * e
    friction = p[6] * (v / (.11 + abs(v)))
    if p[7] == 0:
        dz += .06 * (acc - raw)
    elif p[7] == 1 and (raw - acc) * e > 0:
        dz = 0.
    elif p[7] == 2:  # outside the bank, leaky integrator and direction asymmetry
        dz -= .011 * z
        friction *= 1.38 if v < 0 else .72
    v += acc - friction + x[8]
    x[0], x[1], x[2], x[3] = q + v, v, min(.16, max(-.16, z + dz)), f


@njit(cache=True)
def advance(x, commands, start, stop):
    for m in range(len(x)):
        for t in range(start, stop):
            move(x[m], BANK[m], commands[t])


@njit(cache=True)
def observe(x, commands, packet, y, rx, cut, last, update):
    """Increment a cache only up to the latest accepted *source* stamp.

    packet[t] is the source index carried by the packet available at receive
    slot t, or -1. Duplicates/out-of-order packets never add information.
    """
    accepted = 0
    for t in range(rx, cut + 1):
        s = packet[t]
        if s <= last or s > t or not np.isfinite(y[s]):
            continue
        advance(x, commands, last, s)
        age = s - last
        for m in range(len(x)):
            residual = y[s] - x[m, 0]
            if update == WEIGHT or update == BOTH or update == RLS:
                x[m, 10] = .972 * x[m, 10] + min(25., residual * residual)
            if update == RLS:
                # One-interval local sensitivity to an additive acceleration.
                a = .5 * age * (age + 1.)
                x[m, 9] = .992 * x[m, 9] + a * a
                b = x[m, 8] + a * residual / x[m, 9]
                x[m, 8] = min(.018, max(-.018, b))
            if update == STATE or update == BOTH or update == RLS:
                x[m, 0] += .45 * residual
                x[m, 1] += .065 * residual / age
        last = s
        accepted += 1
    return last, accepted


@njit(cache=True)
def belief(x, commands, last, issue):
    """Predict across the suffix on a copy. The packet cache is unchanged."""
    z = x.copy()
    advance(z, commands, last, issue)
    score = z[:, 10]
    w = np.exp((score.min() - score) / 6.)
    return z, w / w.sum()


@njit(cache=True)
def outer(r, t, q, theta):
    # Simulated feedback gain and preview. A control policy, not raw reference.
    u = r[t + 8] + theta[0] * (r[t] - q) + theta[1] * (r[t + 20] - r[t])
    return min(240., max(-240., u))


@njit(cache=True)
def rollout(x, w, r, actions):
    """One common first command, then 2 ms delayed branch-local feedback.

    r[0] is the reference at issue, while forecast[0] is q(issue+1).
    """
    q0 = (w * x[:, 0]).sum()
    y = np.empty((len(actions), len(x), H))
    for j in range(len(actions)):
        first = outer(r, 0, q0, actions[j])
        for m in range(len(x)):
            z = x[m].copy()
            u = first
            for t in range(H):
                if t > 0 and t % STEP == 0:
                    u = outer(r, t, y[j, m, t-3], actions[j])
                move(z, BANK[m], u)
                y[j, m, t] = z[0]
    return y


@njit(cache=True)
def losses(y, w, r, average_trajectory):
    out = np.zeros(len(y))
    for j in range(len(y)):
        if average_trajectory:
            q = np.zeros(H)
            for m in range(len(w)):
                q += w[m] * y[j, m]
            out[j] = np.sqrt(np.mean((q - r[1:H+1]) ** 2))
        else:
            for m in range(len(w)):
                out[j] += w[m] * np.sqrt(np.mean((y[j, m] - r[1:H+1]) ** 2))
    return out


@njit(cache=True)
def response_kernel(x, w, r):
    """A local affine response shared by all proposals and all CEM rounds."""
    d = np.array([[.12, .35], [.14, .35], [.12, .37]])
    y = rollout(x, w, r, d)
    for k in (1, 2):
        y[k] = (y[k] - y[0]) / .02
    return y


@njit(cache=True)
def approximate(kernel, w, r, proposals):
    scores = np.zeros(len(proposals))
    for j in range(len(proposals)):
        a, b = proposals[j, 0] - BASE[0], proposals[j, 1] - BASE[1]
        for m in range(len(w)):
            sq = 0.
            for k in range(H):
                error = (kernel[0, m, k] + a * kernel[1, m, k]
                         + b * kernel[2, m, k] - r[k+1])
                sq += error * error
            scores[j] += w[m] * np.sqrt(sq / H)
    return scores


@njit(cache=True)
def cem(x, w, r, normal, screen, audit):
    """Fixed compute. Optional shadow audit is excluded from speed timings."""
    best = BASE.copy()
    best_loss = np.inf
    mu = BASE.copy()
    sd = np.array([.39, .60])
    errors, misses, flips, regret = 0., 0, 0, 0.
    kernel = np.empty((3, len(w), H))
    if screen:
        kernel = response_kernel(x, w, r)
    for it in range(ROUNDS):
        a = mu + sd * normal[it]
        a[:, 0] = np.clip(a[:, 0], -.3, 1.)
        a[:, 1] = np.clip(a[:, 1], -.2, 1.8)
        a[0] = best
        if screen:
            rough = approximate(kernel, w, r, a)
            keep = np.argsort(rough)[:TOP]
            shortlist = a[keep]
        else:
            shortlist = a
        exact = losses(rollout(x, w, r, shortlist), w, r, False)
        order = np.argsort(exact)
        if exact[order[0]] < best_loss:
            best_loss = exact[order[0]]
            best = shortlist[order[0]].copy()
        if screen and audit:
            # Same proposals, same state, without changing either the next
            # proposal distribution or the selected command.
            all_cost = losses(rollout(x, w, r, a), w, r, False)
            gap = exact[order[0]] - all_cost.min()
            misses += int(gap > 1.e-9)
            flips += int(all_cost[keep[0]] - all_cost.min() > 1.e-9)
            regret += max(0., gap)
            errors += np.mean(np.abs(rough - all_cost))
        elite = shortlist[order[:ELITE]]
        for k in range(2):
            mu[k] = elite[:, k].mean()
            sd[k] = max(.025, elite[:, k].std())
    return best, best_loss, errors, misses, flips, regret


def parent(i):
    """Independent development trajectory; each method reuses the same draws."""
    rng = np.random.default_rng(511700 + i)
    p = BANK[i // 2 % 8].copy()
    if i % 2:
        p[[0, 1, 2, 3, 5, 6]] *= rng.uniform(.75, 1.25, 6)
        p[7] = 2.
    t = np.arange(END + H + STEP + 20)
    amp, period = rng.uniform(38, 120), rng.uniform(155, 375)
    phase = 2 * np.pi * (t - PRE) / period + rng.uniform(-np.pi, np.pi)
    r = amp * (.78 * np.sin(phase) + .22 * np.sin(2.5 * phase))
    cmd = np.full(END, np.nan)
    cmd[:PRE] = r[:PRE] * np.minimum(1., t[:PRE] / 80.)
    packet = np.arange(END) - rng.integers(1, 4, END)
    packet[rng.random(END) < .07] = -1
    # A known outage to test stale-cache rejection, in one quarter of parents.
    if i % 4 == 0:
        packet[PRE + 100:PRE + 146] = -1
    noise = rng.normal(0., .075, END + 1)
    normal = rng.standard_normal((CYCLES, ROUNDS, N, 2))
    return p, r, cmd, packet, noise, normal


@njit(cache=True)
def execute(z, p, cmd, noise, y, truth, start, stop):
    """Only the trajectory selected for this episode creates new packets."""
    for t in range(start, stop):
        move(z, p, cmd[t])
        truth[t+1] = z[0]
        y[t+1] = np.rint((z[0] + noise[t+1]) * 5.) / 5.
