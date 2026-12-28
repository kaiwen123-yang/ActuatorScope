"""BAM history-only load / sliding-friction balances, evaluated on existing XL-330 data.

Mass labels are used by the outer loop to pair optional calibration runs and
to score. Fit and predict functions never receive the tip mass. Only the
oracle uses the label as an input. No future samples enter the inference.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import nnls, brentq

DIGEST = "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546"
# Rhoban/bam a3d02daa, params/xl330/m6.json. SI units.
KT = .3459739511711113
R = 2.501880848390462
JA = .001573222677933975
Q0 = .01499659309559756
FC = .011919956825702578
BV = .005788445053875673
BETA = 4096 / (2*np.pi*256*885)
G = 9.80665
LEVEL = .75


def unpack(folder):
    raw = (folder/"xl330.zip").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unverified XL-330 source")
    dataset = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json"):
                continue
            d = json.loads(z.read(name))
            if d["trajectory"] not in ("steps", "sin_sin"):
                continue
            label = (d["mass"], d["length"], d["kp"])
            key = (label, d["trajectory"])
            assert key not in dataset and all(e["torque_enable"] for e in d["entries"])
            x = np.array([[e[k] for k in ("timestamp", "goal_position", "position", "speed", "load")]
                          for e in d["entries"]], dtype=float)
            assert np.all(np.diff(x[:, 0]) > 0) and np.isfinite(x).all()
            dataset[key] = ((d["length"], d["arm-mass"], d["kp"], d["vin"]), x)
    assert len(dataset) == 120
    return dataset


def sample(x, phase):
    # Only the latest native sample whose timestamp is no later than poll.
    t = x[:, 0]
    poll = np.arange(phase, 6000, 20) / 1000.
    poll = poll[(poll >= t[0]) & (poll <= t[-1])]
    ids = np.searchsorted(t, poll, side="right")-1
    assert np.all(t[ids] <= poll)
    return poll, x[ids].copy()


def balance(info, data, width, channel, step, *, with_intervals=False):
    """Return [mass column, Coulomb column, viscous column, target] in torque units.

    A moving window is valid only for continuous signed sliding. No static
    friction equality is imposed on zero-speed samples.
    """
    length, rod, kp, vin = info
    t, u, q, v, duty = data.T
    # Calibration measures the speed in rad/s. Motor back-EMF is explicit.
    if channel == "position":
        pwm = np.clip(kp*BETA*(u-q), -1, 1)
    elif channel == "pwm":
        pwm = duty
    else:
        raise ValueError(channel)
    motor = KT/R * (vin*pwm-KT*v)
    dt = np.diff(t)
    sign = np.sign(v)
    ok = (sign[:-1]*sign[1:] > 0) & (np.minimum(abs(v[1:]), abs(v[:-1])) > .12)
    ok &= (dt > .005) & (dt <= .040)
    if step:
        ok &= np.diff(u) == 0
        # Transport delay: exclude also the first interval after a step.
        ok[1:] &= np.diff(u)[:-1] == 0
    def total(a):
        return np.convolve(a, np.ones(width), mode="valid")
    use = total(ok.astype(float)) == width
    span = total(dt)[use]
    def avg(z):
        return total(.5*(z[:-1]+z[1:])*dt)[use] / span
    acc = (v[width:]-v[:-width])[use]/span
    grav = G*length*avg(np.sin(q+Q0))
    rhs = avg(motor) - (JA + rod*length**2/3)*acc - .5*rod*grav
    z = np.column_stack((length**2*acc+grav, avg(sign), avg(v), rhs))
    if with_intervals:
        # Sufficient information for nonlinear losses at each integration node.
        start = np.flatnonzero(use)
        idx = start[:, None]+np.arange(width+1)
        return z, motor[idx], G*length*np.sin(q[idx]+Q0), v[idx], np.diff(t[idx], axis=1)
    return z


def estimate(z, method):
    if method == "fixed":
        p = 1
    elif method == "joint_c":
        p = 2
    elif method == "joint_cv":
        p = 3
    else:
        raise ValueError(method)
    theta = np.array([0., FC, BV])
    a = z[:, :3]
    rhs = z[:, 3] - a[:, p:]@theta[p:]
    x = a[:, :p]
    scale = np.linalg.norm(x, axis=0)
    if len(x) < p or np.min(scale) < 1e-12 or np.linalg.matrix_rank(x) < p:
        return np.full(3, np.nan), np.nan
    condition = np.linalg.cond(x/scale)
    theta[:p] = nnls(x/scale, rhs)[0]/scale
    return theta, condition


def make_prefix(info, poll, x, cut):
    """Construct only the observations strictly before the second 0.75 step."""
    a, b, _ = cut
    ok = poll < cut[2]
    old = x[ok]
    q1 = np.median(x[(poll >= a) & (poll < b), 2][-8:])
    qh = np.median(old[-8:, 2])
    assert old[-1, 0] < cut[2] and old[-1, 1] == 1.55
    length, rod, kp, vin = info
    kgain = KT*vin*kp*BETA/R
    single = kgain*(1.55-qh)/(G*length*np.sin(qh+Q0)) - .5*rod
    return old, q1, max(0., single)


def predict(info, mass, q1):
    length, rod, kp, vin = info
    ratio = G*length*(mass+.5*rod)/(KT*vin*kp*BETA/R)
    def excess(q):
        return LEVEL-q-ratio*np.sin(q+Q0)
    # The monotone branch around the operating point. Do not clip a bad prediction.
    def invert(offset):
        f = lambda x: excess(x)+offset
        if f(-1.5)*f(1.5) > 0:
            return np.nan
        return brentq(f, -1.5, 1.5)
    if not np.isfinite(mass):
        return np.nan, np.nan, np.nan
    return invert(0.), invert(excess(q1)), excess(q1)


def check_residual(z, theta):
    if not len(z):
        return np.nan
    return np.sqrt(np.mean((z[:, :3]@theta-z[:, 3])**2))*1000

def one_history(info, step, sine, phase, cut, width, channel, *, with_intervals=False):
    clock, obs = sample(step, phase)
    pre, q1, single = make_prefix(info, clock, obs, cut)
    sine_obs = sample(sine, phase)[1]
    xp = balance(info, pre, width, channel, True, with_intervals=with_intervals)
    xs = balance(info, sine_obs, width, channel, False, with_intervals=with_intervals)
    # Evaluate only windows on a disjoint suffix, discarding the first two
    # polls while the controller is changing its target.
    valid = obs[(clock >= cut[2]+.040) & (obs[:, 0] >= cut[2]+.020)]
    zz = balance(info, valid, width, channel, True, with_intervals=with_intervals)
    # No independent sine trial is assumed available in the primary comparison.
    return q1, single, xp, xs, zz


def panel(dataset):
    for (mass, length, gain), traj in sorted(dataset):
        if traj != "steps":
            continue
        key = (mass, length, gain)
        info, step = dataset[key, traj]
        sin_info, sine = dataset[key, "sin_sin"]
        assert sin_info == info
        t, u = step[:, 0], step[:, 1]
        j = 1+np.flatnonzero(np.diff(u))
        assert list(u[j]) == [.75, 1.55, .75, 0.]
        cut = t[j[:3]]
        plateau = (t >= t[j[3]-1]-.15) & (t < t[j[3]])
        truth = np.median(step[plateau, 2])
        for phase in range(20):
            for width, channel in [(3, "position"), (1, "position"), (3, "pwm")]:
                q1, single, xp, xs, zz = one_history(info, step, sine, phase, cut, width, channel)
                for source, x in [("pre", xp), ("sine", xs), ("both", np.vstack([xp, xs]))]:
                    cases = ["fixed", "joint_c", "joint_cv"]
                    if source == "pre":
                        cases += ["single", "label"]
                    for method in cases:
                        if method in ("single", "label"):
                            theta = np.array([single if method == "single" else mass, FC, BV])
                            cond = np.nan
                        else:
                            theta, cond = estimate(x, method)
                        eq, reflected, r1 = predict(info, theta[0], q1)
                        side = float((eq-q1)*(truth-q1) > 0) if np.isfinite(eq) else np.nan
                        yield dict(mass_g=round(mass*1000), arm_cm=round(length*100),
                                   gain=gain, phase_ms=phase, intervals=width, channel=channel,
                                   source=source, method=method, observations=len(x),
                                   n_negative=int((x[:, 1] < 0).sum()), n_suffix=len(zz),
                                   cond=cond, mass_fit_g=theta[0]*1000,
                                   mass_abs_g=abs(theta[0]-mass)*1000, fc_mNm=1000*theta[1],
                                   damping_mNms=1000*theta[2], fit_mNm=check_residual(x, theta),
                                   suffix_mNm=check_residual(zz, theta),
                                   static_abs_mrad=1000*abs(eq-truth),
                                   history_abs_mrad=1000*abs(reflected-truth), shift_correct=side)


KEY = ("mass_g", "arm_cm", "gain", "intervals", "channel", "source", "method")


def summarize(rows):
    from collections import defaultdict
    groups = defaultdict(list)
    for record in rows:
        groups[tuple(record[k] for k in KEY)].append(record)
    for key, group in groups.items():
        assert sorted(x["phase_ms"] for x in group) == list(range(20))
        row = dict(zip(KEY, key))
        for field in group[0]:
            if field in KEY or field == "phase_ms":
                continue
            values = np.array([x[field] for x in group])
            valid = values[np.isfinite(values)]
            row[field] = float(np.median(valid)) if len(valid) else np.nan
            if field in ("mass_abs_g", "history_abs_mrad", "suffix_mNm", "shift_correct"):
                row[field+"_phases"] = len(valid)
            if field in ("mass_fit_g", "fc_mNm", "damping_mNms"):
                row[field+"_zero"] = int((valid <= 1e-9).sum())
        yield row


def run(folder, output):
    dataset = unpack(folder)
    rows = list(summarize(panel(dataset)))
    assert len(rows) == 60*3*11
    output.mkdir(parents=True, exist_ok=True)
    with (output/"bam_identify.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("NA" if isinstance(v, float) and not np.isfinite(v) else v)
                        for k, v in row.items()})
    print(len(rows), "file-conditions; partial fit / history / suffix",
          [sum(x[k+"_phases"] < 20 for x in rows)
           for k in ("mass_abs_g", "history_abs_mrad", "suffix_mNm")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("checks require Python without -O")
    run(args.input, args.output)
