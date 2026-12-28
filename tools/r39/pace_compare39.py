"""Retrospective relative frequency response of the two PACE channels.

No on-line claims. The observed motor channel is a conditioning signal for
the *whole* record. No per-evaluation-record alignment or parameter tuning.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public11.records import _Arrays, require

DIGEST = "4e9c9d9294f88d0ccc6bd67ac4f61fa63ce16bf65da47a14dd272f3f6a9eba57"
N = 25000
GRID = np.arange(N) / 1000
F = np.fft.rfftfreq(N, .001)
RADIUS = {"low_mass": .159, "medium_mass": .216, "high_mass": .273}
MASSES = ("free", "adapter", *RADIUS)
GAINS = ("p_60_d_2", "p_145_d_5", "p_250_d_10")
METHODS = ("rigid", "delay", "sensors", "two", "two_sensors", "two_fixed", "shared_frf",
           "sensors_wide", "two_sensors_wide", "two_shaft")


def inertia(tag):
    """Only added load inertia. Bare output inertia enters separately."""
    if tag == "free":
        return 0.
    return .00867 + (0. if tag == "adapter" else .00018 + .503 * RADIUS[tag] ** 2)


def raw_channels(folder):
    with zipfile.ZipFile(folder / "pace_slice.zip") as z:
        raw = z.read("pace_data/1_in_air/single_drive/trajectories.npy")
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "PACE digest")
    stream = io.BytesIO(raw)
    del raw
    require(np.lib.format.read_magic(stream) == (1, 0), "version")
    require(np.lib.format.read_array_header_1_0(stream) == ((), False, np.dtype("O")), "shape")
    data = _Arrays(stream).load().item()
    stream.close()
    require(set(data) == set(MASSES), "load names")
    return data


def load_data(folder):
    data = raw_channels(folder)
    with zipfile.ZipFile(folder / "pace_slice.zip") as z:
        saved = z.read("pace_data/1_in_air/single_drive/trajectories_sim.npy")
    require(hashlib.sha256(saved).hexdigest() ==
            "617e55c42e2240515a97f562a4d3012db67c12a095bb94965e3c092a8763c9f3",
            "saved output digest")
    f = io.BytesIO(saved)
    require(np.lib.format.read_magic(f) == (1, 0), "version")
    require(np.lib.format.read_array_header_1_0(f) == ((), False, np.dtype("O")), "shape")
    simulation = _Arrays(f).load().item()
    spectra = {}
    for load in MASSES:
        require(set(data[load]) == set(GAINS), "PD settings")
        for gain in GAINS:
            d = data[load][gain]
            t = d["time"]
            require(t[0] == 0 and t[-1] >= GRID[-1] and np.all(np.diff(t) >= 0), "bad clock")
            keep = np.r_[t[1:] > t[:-1], True]
            series = []
            for key in ("motor_vel", "dof_vel", "motor_pos", "dof_pos"):
                x = np.interp(GRID, t[keep], d[key][keep])
                if key.startswith("motor_"):
                    x /= 5.6
                if key.endswith("pos"):
                    require(np.max(abs(np.diff(x))) < .2, "angular wrap")
                series.append(x - x.mean())
            w = simulation[load][gain]["dof_vel"].astype(float)
            tq = t[::25][:len(w)]
            require(len(tq) == len(w) and np.all(np.diff(tq)>0), "B9 times")
            # This logged calibration-run output is for scoring only.
            x = np.interp(GRID, tq, w)
            series.append(x - x.mean())
            spectra[load, gain] = np.fft.rfft(series)
    return spectra


def transfer(name, x, s, added):
    """Relative observation filter and the load-side equation given the rotor.

    Parameters: gain, relative delay in ms, motor/joint time constants in ms
    and damping ratios, then log(K), log(C), log(b_load), log(J_bare).
    The relative observation filter may lead. This is not a causal inverse.
    """
    h = np.ones_like(s, dtype=complex)
    if name in ("delay", "sensors", "two_sensors"):
        h *= x[0] * np.exp(-s * x[1] * .001)
    if name in ("sensors", "two_sensors"):
        tm, dm, tj, dj = x[2:6]
        sm, sj = s * (tm * .001), s * (tj * .001)
        h *= (1 + 2 * dm * sm + sm**2) / (1 + 2 * dj * sj + sj**2)
    if name in ("two", "two_sensors"):
        k, c, b, j = np.exp(x[-4:])
        h = h * (k + c * s) / (k + (c + b) * s + (added + j) * s**2)
    return h


def folds():
    for kind, axis, labels in (("load", 0, MASSES), ("gain", 1, GAINS)):
        for label in labels:
            names = [(m, k) for m in MASSES for k in GAINS]
            yield kind, label, [x for x in names if x[axis] != label], [x for x in names if x[axis] == label]


def fit_relative(train, ix, name, fixed=False, *, wide=False, shaft=False):
    # Normalized by each train file's observed joint energy. Exact sufficient
    # statistics per load/frequency for a complex squared-error criterion.
    groups = sorted({tag for tag, _ in train})
    rows = []
    for tag in groups:
        a = np.stack([xy[:2, ix] for (m, _), xy in train.items() if m == tag])
        scale = 1 / np.sum(abs(a[:, 1])**2, axis=1, keepdims=True)
        ex = np.sum(scale * abs(a[:, 0])**2, axis=0)
        cross = np.sum(scale * np.conj(a[:, 0]) * a[:, 1], axis=0)
        rows.append((ex, cross))
    e, cross = np.stack(rows, axis=1)
    e = e.real
    if name == "shared_frf":
        # Flexible common linear observation contrast. 0.5 Hz Gaussian width.
        h = gaussian_filter1d(cross.sum(0), 12.5) / gaussian_filter1d(e.sum(0), 12.5)
        return lambda tag: h, dict(mode="nonparametric")
    if name == "rigid":
        return lambda tag: np.ones(len(ix)), {}
    s = 2j * np.pi * F[ix]
    mass_of = (lambda _: inertia("low_mass")) if fixed else inertia
    loads = np.array([mass_of(t) for t in groups])[:, None]
    target = cross / e
    def residual(x):
        z = np.sqrt(e) * (transfer(name, x, s, loads) - target)
        return np.r_[z.real.ravel(), z.imag.ravel()]
    bounds = []
    if name in ("delay", "sensors", "two_sensors"):
        bounds.extend([(.95, 1.05), (-12, 12)])
    if name in ("sensors", "two_sensors"):
        bounds.extend([(.1, 30), (.45, 2), (.1, 30), (.45, 2)])
    if name in ("two", "two_sensors"):
        bounds.extend(np.log([[5, 1e6], [.01, 200], [.0001, 2], [2e-5, .0165]]).tolist())
    if wide:
        # Post hoc sensitivity to the originally active damping bounds.
        bounds[3] = bounds[5] = (.2, 6.)
    if shaft:
        # Reported reduced planet and shaft terms total about 35 micro kg m^2.
        bounds[-1] = np.log([2.e-5, 6.e-5])
    low, high = np.array(bounds).T
    starts = []
    for profile, values in (
        ([5, .85, 3, .8], [1200, 3, .03, .001]),
        ([3, .7, 5, .55], [160, 1.5, .1, .01]),
        ([10, 1, 8, 1], [30000, 10, .005, .005]),
    ):
        x = [] if name == "two" else [1., 0.]
        if name in ("sensors", "two_sensors"):
            x += profile
        if name in ("two", "two_sensors"):
            vals = [*values[:3], .000035] if shaft else values
            x += np.log(vals).tolist()
        starts.append(x)
    solutions = [least_squares(residual, x, bounds=(low, high), x_scale="jac",
                               ftol=1e-8, gtol=1e-8, xtol=1e-8, max_nfev=240)
                 for x in (starts[:1] if name == "delay" else starts)]
    best = min(solutions, key=lambda r: r.cost)
    retry = not best.success
    if retry:
        trial = least_squares(residual, best.x, bounds=(low, high), x_scale="jac",
                              ftol=1e-8, gtol=1e-8, xtol=1e-8, max_nfev=1600)
        solutions.append(trial)
        best = min((r for r in solutions if r.success), key=lambda r: r.cost)
    x = best.x.copy()
    params = dict(retry=retry, nfev=int(best.nfev), success=bool(best.success),
                  near_bound=np.flatnonzero(np.minimum(x-low, high-x)/(high-low) < .001).tolist(),
                  costs=[float(r.cost) for r in solutions],
                  start_success=[bool(r.success) for r in solutions])
    parms = x.copy()
    if name in ("two", "two_sensors"):
        parms[-4:] = np.exp(parms[-4:])
    params["params"] = parms.tolist()
    return lambda tag: transfer(name, x, s, mass_of(tag)), params


def score(d, ix, h):
    p, q, m, j, saved = d[:, ix]
    def series(a):
        z = np.zeros(len(F), complex)
        z[ix] = a
        return np.fft.irfft(z, n=N)
    def rel(a, b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    def p99(a):
        return np.percentile(abs(series(a)), 99)
    v, real = h*p, p99(q)
    low = F[ix] < 25.
    late = GRID >= 20
    return dict(v_rel=rel(v, q), v_low_rel=rel(v[low], q[low]),
                q_rel=rel(h*m, j), v_rmse=np.sqrt(2*np.sum(abs(v-q)**2))/N,
                late_v_rmse=np.sqrt(np.mean(series(v-q)[late]**2)),
                v99_true=real, v99_est=p99(v), v99_abs=abs(p99(v)-real),
                residual_ge25_share=np.sum(abs((v-q)[~low])**2)/np.sum(abs(v-q)**2),
                saved_v_rel=rel(h*saved, q), saved_v99=p99(h*saved),
                saved_v99_abs=abs(p99(h*saved)-real), max_gain=np.max(abs(h)))


def run_fold(job):
    split, label, fit_keys, test_keys, all_series = job
    assert set(fit_keys).isdisjoint(test_keys) and set(fit_keys+test_keys) == set(all_series)
    train = {k: all_series[k][:2] for k in fit_keys}
    out, configs = [], []
    for hz in (100, 25):
        ix = np.flatnonzero((F >= .4) & (F <= hz))
        for method in METHODS:
            fixed = method == "two_fixed"
            main = "two_sensors" if fixed or method == "two_shaft" else method.removesuffix("_wide")
            get_h, params = fit_relative(train, ix, main, fixed, wide=method.endswith("_wide"),
                                         shaft=method == "two_shaft")
            configs.append(dict(split=split, hold=label, hz=hz, method=method, **params))
            for load, gain in test_keys:
                h = get_h(load)
                res = score(all_series[load, gain], ix, h)
                assert np.isfinite(list(res.values())).all()
                out.append(dict(split=split, hold=label, hz=hz, method=method,
                                load=load, pd=gain, **res))
    return out, configs


def calculate(data, workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(*fold, data) for fold in folds()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_fold, jobs))
    rows = [r for oo, _ in results for r in oo]
    cfg = [c for _, cc in results for c in cc]
    assert len(rows) == 2*2*len(METHODS)*15 and len(cfg) == 8*2*len(METHODS)
    return rows, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    assert __debug__ and 1 <= args.workers <= 8
    rows, cfg = calculate(load_data(args.input), args.workers)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "pace_relative.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (args.output / "pace_params.json").open("x") as f:
        json.dump(cfg, f, allow_nan=False, indent=1, sort_keys=True)
        f.write("\n")
    print(len(rows), len(cfg), "unsuccessful best", sum(not x.get("success", True) for x in cfg))


if __name__ == "__main__":
    main()
