"""Cross-condition prediction of the second BAM step. No hardware interface.

The C++ batch interface accepts only one-dimensional control histories, known
fixture metadata, an assigned mass, and the known second target. The scoring
trajectory lives in a separate array. Use the verified P11 public bundle.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import qmc
from bam_compare39 import (unpack, sample, estimate, predict, balance, make_prefix,
                           R, KT, BETA, G, Q0, BV, FC)
from bam_shape39 import settings

NAMES = ("stop", "Dahl", "LuGre", "GMS", "stop_load", "Dahl_load",
         "LuGre_load", "GMS_load", "M6_fixed")
CUTS = (0, 100, 200, 300, 400)
MASSES = ("label", "prefix", "calibrated")
NPAST = 256
SIZE = 6 + 4*NPAST
TICKS = np.arange(1, 50)*.020
BASE = np.array([FC, .0008513719673776765/FC, .2606668812858925, BV,
                 .015, .01, .015, 4., 8.528815753151498])
RANGES = np.array([[.004, .16], [.005, 2.], [.03, 2.], [1e-5, .04],
                   [.0004, .12], [.0001, .1], [.0005, .2], [1.25, 12.]])


def shared(lib):
    handle = ct.CDLL(str(lib.resolve()))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    h = handle.rollout
    h.argtypes = [array, ct.c_int, array, ct.c_int, ct.c_int, ct.c_double, array]
    h.restype = None
    return h


def build(folder):
    folder.mkdir(exist_ok=True, parents=True)
    lib = folder/"kernel.so"
    assert not lib.exists()
    subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-ffp-contract=off", "-fPIC", "-shared", str(Path(__file__).with_name("stop_kernel39.cpp")),
                    "-o", str(lib)], check=True)
    return lib


def run(fn, x, code, params, init=0, dt=.001):
    assert x.ndim==2 and x.shape[1]==SIZE and 0 <= code < len(NAMES)
    assert params.shape==(9,) and init in (0, 1, 2) and .0001 <= dt <= .002
    out = np.empty((len(x), 49))
    fn(np.ascontiguousarray(x, dtype="d"), len(x), np.ascontiguousarray(params, dtype="d"),
       code if code!=8 else 4, init, dt, out)
    if not np.isfinite(out).all() or np.max(np.abs(out))>10:
        raise ArithmeticError("invalid mechanical trajectory")
    return out


def decode(code, unscaled):
    if code==8:
        return BASE.copy()
    fields = [[0, 1, 2, 3], [0, 3, 4], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6, 7]][code%4]
    z = BASE.copy()
    z[-1] = 2.
    box = RANGES.copy()
    if code >= 4:
        box[0] = [FC*.25, FC*2.5]
    a, b = np.log(box[fields]).T
    z[fields] = np.exp(a + (b-a)*unscaled[fields])
    return z


def features(info, clock, obs, switch, phase, cut):
    """Strictly earlier than query. A pre-step cut may not see the first response."""
    at = switch+cut*.001
    ok = clock < at-1e-10
    src = obs[ok, :4].copy()
    # Polling can repeat the same native packet. Do not integrate it twice.
    src = src[np.r_[True, np.diff(src[:, 0]) > 0]]
    assert len(src) and len(src)<=NPAST and src[-1,0]<at
    src[:, 0] -= switch
    assert np.all(np.diff(src[:,0]) > 0)
    record = np.zeros(SIZE)
    record[:4] = info
    record[5] = len(src)
    record[6:6+4*len(src)] = src.ravel()
    if not cut:
        assert src[-1,1]==1.55
    return record


def inputs(info, step, sine, phase, switch):
    poll, obs = sample(step, phase)
    old, q1, _ = make_prefix(info, poll, obs, switch)
    cal = sample(sine, phase)[1]
    pre = balance(info, old, 3, "position", True, with_intervals=True)
    sin = balance(info, cal, 3, "position", False, with_intervals=True)
    mm = {(tag, fixed): mass for tag, fixed, n, mass, scale, loss, norm
          in settings(pre, sin, info[1])}
    x = np.stack([features(info, poll, obs, switch[2], phase, c) for c in CUTS])
    m = [mm["pre",True], mm["both",True]]
    return x, q1, np.array(m)


def target(raw, idx):
    t, u, q = raw[:, :3].T
    end = t[idx[3]-1]
    hold = (t<=end) & (t>=end-.15)
    tm = t[idx[2]]
    assert end-tm >= .97 and u[idx[2]] == .75
    return np.interp(tm+TICKS, t[:idx[3]], q[:idx[3]]), np.median(q[hold])


def read_case(job):
    key, info, raw, sine = job
    idx = 1+np.flatnonzero(np.diff(raw[:,1]))
    assert list(raw[idx,1]) == [.75, 1.55, .75, 0.]
    switch = raw[idx[:3],0]
    logs = [inputs(info, raw, sine, h, switch) for h in range(20)]
    x, q1, blind = [np.array(v) for v in zip(*logs)]
    trace, end = target(raw, idx)
    return key, x, q1, blind, trace, end


def split(keys):
    for name, axis in (("load",0), ("gain",2)):
        for v in np.unique(keys[:,axis]):
            test = np.flatnonzero(keys[:,axis]==v)
            train = np.flatnonzero(keys[:,axis]!=v)
            assert len(test) == (15 if axis==0 else 12)
            yield name, v, train, test


def objective(fn, records, path, end, code, params):
    y = run(fn, records, code, params)
    ep = np.median(y[:,41:49], axis=1)
    motion = np.sqrt(np.mean((y[:,:40]-path[:,:40])**2, axis=1))
    return np.mean(abs(ep-end)+.25*motion)


def calibrate(fn, code, tr, initseed):
    x, y, e = tr
    if code == 8:
        return BASE, objective(fn, x, y, e, code, BASE), 1
    def value(u):
        return objective(fn, x, y, e, code, decode(code,u))
    rng = np.random.default_rng(initseed)
    z = qmc.Sobol(8, scramble=True, seed=initseed).random_base2(8)
    losses = np.array([value(u) for u in z])
    for sigma in (.18,.08,.035,.015):
        roots = z[np.argsort(losses, kind="stable")[:8]]
        u = np.clip(np.repeat(roots,8,axis=0)+rng.normal(size=(64,8))*sigma,0.,1.)
        z = np.vstack([z,u])
        losses = np.r_[losses, [value(w) for w in u]]
    best = np.argmin(losses)
    return decode(code,z[best]), float(losses[best]), len(losses)


def fit_one(job):
    path, name, value, code, train, seed = job
    fn = shared(Path(path))
    params, loss, tries = calibrate(fn,code,train,seed+code)
    return dict(split=name, hold=float(value), method=NAMES[code], params=params.tolist(),
                train_loss_rad=float(loss), tries=tries)

def prepare(folder, output, workers, seed):
    lib = build(output)
    ds = unpack(folder)
    jobs = [(key, *ds[key, "steps"], ds[key, "sin_sin"][1]) for key, k in sorted(ds) if k=="steps"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        z = list(pool.map(read_case, jobs))
        keys, x, q1, blind, trace, end = (np.array(col) for col in zip(*z))
        assert x.shape == (60,20,5,SIZE)
        # Labels are separated from the mechanical input matrix.
        np.savez(output/"prefix.npz", keys=keys, x=x, first=q1, blind=blind)
        np.savez(output/"score_only.npz", trace=trace, end=end)
        print("prepared",len(keys),"records")
        pending = []
        for name, value, train, test in split(keys):
            rows = x[train][:,[0,10],0].reshape(-1,SIZE).copy()
            rows[:,4] = np.repeat(keys[train,0], 2)
            yy = np.repeat(trace[train], 2, axis=0)
            ee = np.repeat(end[train], 2)
            assert not np.intersect1d(train,test).size
            for code in range(len(NAMES)):
                pending.append((str(lib),name,value,code,(rows,yy,ee),seed))
        with (output/"stop_parameters.jsonl").open("x") as f:
            for i, r in enumerate(pool.map(fit_one,pending),1):
                f.write(json.dumps(r, allow_nan=False)+"\n")
                f.flush()
                print("fit",i,r["split"],r["hold"],r["method"],round(r["train_loss_rad"]*1000,3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=3913)
    a = p.parse_args()
    assert __debug__ and 1 <= a.workers <= 12
    prepare(a.input, a.output, a.workers, a.seed)
