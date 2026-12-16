"""AS-P13QD: generate one independent history-based response bank and check prior inputs."""
import argparse
import ctypes as ct
import os
import subprocess
import time
from pathlib import Path
from types import FunctionType

import numpy as np

from tools.risk12.core import array_sha, digest, json_read, pin, require, rms, save_npz, write
from tools.risk13 import evidence as old

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = {**old.SPLITS, "S":(0, 256)}
S_ROOT = 13121672
LIB = None


def library(work):
    global LIB
    if LIB is None:
        source = HERE/"response.cpp"
        dest = work/f"response_{digest(source)[:16]}.so"
        if not dest.exists():
            temp = dest.with_suffix(".tmp")
            subprocess.run(["g++", "-O3", "-ffp-contract=off", "-std=c++17", "-fPIC",
                            "-shared", "-fopenmp", str(source), "-o", str(temp)], check=True)
            os.replace(temp, dest)
        LIB = ct.CDLL(str(dest)).reduced
        LIB.argtypes = [ct.c_int, ct.c_int]+[ct.c_void_p]*5
        LIB.restype = None
    return LIB


def reduced(rx, plan, gain, ref, work):
    n = len(rx)
    require(rx.shape == (n, 240, 8) and plan.shape == (n, 7, 200) and gain.shape == (n, 7)
            and ref.shape == (n, 200), "input shape")
    require(np.all((rx[:, :, 3] >= 0) & (rx[:, :, 3] < .1)), "invalid sample age")
    args = [np.ascontiguousarray(v, np.float64) for v in (rx, plan, gain, ref)]
    require(all(np.isfinite(a).all() for a in args), "nonfinite records")
    z = np.empty((n, 8, 7, 11))
    library(work)(n, int(os.environ.get("AS_THREADS", "3")), *(a.ctypes.data for a in args), z.ctypes.data)
    require(np.isfinite(z).all(), "divergent fit")
    return z


def independent(z, rx, plan, gain, ref):
    # No original model predictions enter this routine. The direct head sees
    # causal log summaries and pre-specified commands plus reduced-model responses.
    raw = z[..., 0]
    score = z[:, :, 0, 6]
    weights = 1/(.01+score)
    weights /= weights.sum(1, keepdims=True)
    def avg(a):
        return np.einsum("nk,nkj->nj", weights, a)
    cost = avg(raw)
    gap = raw-raw.min(axis=2, keepdims=True)
    u = rx[:, :, 0]
    last = np.maximum.accumulate(np.where(rx[:, :, 4] == 0, np.arange(240), -1), axis=1)
    a = rx[np.arange(len(rx))[:, None], last.clip(min=0)]
    q = np.where(last < 0, u[:, :1], a[:, :, 1])
    current = np.where(last < 0, 0., a[:, :, 5])
    # Groups of 17 ms coincide with programmed update slots, including T1 feedback.
    sent = plan[:, :, ::17]
    shift = plan - plan[:, :1]
    ref_sign = np.where(ref.mean(1) >= ref[:, 0], 1., -1.)
    common = [*z[:, 0, 0, 6:].T, score.mean(1), np.ptp(ref, axis=1)]
    for x in (u-q, np.diff(q, axis=1), current):
        common.extend([rms(x), rms(x[:, -40:]), rms(x[:, -12:]), x[:, -12:].mean(1)*ref_sign])
    features = [gain, cost, cost-cost.min(1, keepdims=True), raw[:, 0], gap.min(1), gap.max(1),
                avg(gap), raw.std(1), avg(z[..., 1]), avg(z[..., 2]), avg(z[..., 3]), avg(z[..., 4]),
                avg(z[..., 5])*ref_sign[:, None], rms(shift), rms(np.diff(sent, axis=2)),
                rms(plan-q[:, None, -1:]), np.max(np.abs(shift), axis=2)]
    for start in (0, 51, 102):
        features.extend([ref_sign[:, None]*shift[:, :, start:start+51].mean(2),
                         ref_sign[:, None]*(sent[:, :, start//17]-q[:, -1:])])
    features.extend(np.broadcast_to(t[:, None], cost.shape) for t in common)
    return dict(kernel=cost, direct=np.stack(features, axis=2).astype("f"))


def regenerate(family, split, ids):
    if split == "S":
        # New stream with unmodified evaluation-branch equations and no change
        # to P13Q's generator globals, files or previously generated R blocks.
        fn = FunctionType(old.new_batch.__code__, dict(vars(old), ROOT_R=S_ROOT))
        return fn(family, ids, S_ROOT)
    return old.new_batch(family, ids, 12121671 if split == "Q" else old.ROOT_R)


def prepare(args):
    prior, work = args.prior, args.work
    work.mkdir(parents=True, exist_ok=True)
    code = args.tools
    check = old.sources(code, args.source)
    require(json_read(prior/"input.lock") == json_read_normalized(check), "wrong prior cache")
    config = dict(source=digest(Path(__file__)), cpp=digest(HERE/"response.cpp"),
                  S_root=S_ROOT, prior=digest(prior/"input.lock"), inherited=check)
    version = pin(work/"inputs.lock", config)
    modules = old.import_simulation(code, work)
    for split in args.splits:
        if split == "S":
            from .rank import lock_check
            policy = lock_check(work)
        else:
            policy = "development"
        dest = work/split
        dest.mkdir(exist_ok=True)
        start, stop = SPLITS[split]
        pieces = []
        data = None
        for k in range(start, start+8 if args.pilot else stop, 8):
            info = dict(split=split, begin=k, policy=policy, inputs=version)
            flag = dest/f"{k:04}.done"
            p = dest/f"{k:04}.npz"
            if not flag.is_file():
                ids = np.arange(k, k+8)
                if split in ("Q", "R", "S"):
                    d = regenerate(modules[0], split, ids)
                else:
                    if data is None:
                        with np.load(args.source/(split+".npz"), allow_pickle=False) as a:
                            data = {key:a[key] for key in ("rx", "plan", "gain", "ref")}
                    d = {key:v[8*(k-start):8*(k-start+8)] for key, v in data.items()}
                rx, plan, gain, ref = (d[key] for key in ("rx", "plan", "gain", "ref"))
                origin = array_sha(rx, plan, gain, 1000*ref)
                z = reduced(rx, plan, gain, ref, work)
                if k == start:
                    # Reverse non-anchor codes without changing physical input.
                    perm = [0, 6, 5, 4, 3, 2, 1]
                    test = reduced(rx[:4], plan[:4, perm], gain[:4, perm], ref[:4], work)
                    np.testing.assert_array_equal(test, z[:4, :, perm])
                out = independent(z, rx, plan, gain, ref)
                if split == "S":
                    inherited = old.estimates(rx, plan, gain, ref, modules)
                    save_npz(dest/f"{k:04}_base.npz", **inherited)
                    save_npz(dest/f"{k:04}_cost.npz", J=rms(1000*d["labels"]-1000*ref[:, None]))
                else:
                    require(json_read(prior/split/flag.name)["origin"] == origin, "history mismatch")
                save_npz(p, **out)
                paths = [p] + ([dest/f"{k:04}_{s}.npz" for s in ("base", "cost")] if split == "S" else [])
                pin(flag, dict(config=info, origin=origin, files={a.name:digest(a) for a in paths}, exit=0))
                print(split, k+8, "done", flush=True)
            marker = json_read(flag)
            require(info == marker["config"] and marker["exit"] == 0 and
                    all(digest(dest/f) == sig for f, sig in marker["files"].items()), "changed output")
            pieces.append(marker)
            write(dest/"heartbeat", dict(time=time.time(), split=split, last=k+8))
        if not args.pilot:
            pin(dest/"set.done", dict(policy=policy, inputs=version, pieces=pieces, exit=0))
        print("PASS", split, len(pieces), flush=True)


def json_read_normalized(d):
    import json
    return json.loads(json.dumps(d))


def load(work, split, key=""):
    require(key in ("", "_base", "_cost") and (not key or split == "S"), "invalid key")
    d = work/split
    stamp = json_read(d/"set.done")
    lo, hi = SPLITS[split]
    require(stamp["inputs"] == digest(work/"inputs.lock") and stamp["exit"] == 0 and
            len(stamp["pieces"])*8 == hi-lo, "wrong population")
    chunks = []
    for k, row in enumerate(stamp["pieces"]):
        path = d/f"{lo+8*k:04}{key}.npz"
        require(digest(path) == row["files"][path.name] and row["exit"] == 0, "data signature")
        with np.load(path, allow_pickle=False) as a:
            chunks.append(dict(a))
    return {k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--tools", type=Path, default=ROOT/"tools")
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=tuple(SPLITS), required=True)
    p.add_argument("--pilot", action="store_true")
    require(1 <= int(os.environ.get("AS_THREADS", "3")) <= 3, "workers")
    prepare(p.parse_args())
