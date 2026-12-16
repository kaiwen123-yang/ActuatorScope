"""Timed P12C validation replay. No training, calibration, private test or device."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from p12_runtime import (FIELDS, STEPS, COMPILE, WORK, SOURCE, TABLE, episode,
                         setup, digest, library, sim)
from study import atomic, encode, heartbeat

MODES = {
    "fixed": (17, tuple(TABLE)),
    "cap2": (2, ("G0", "weight", "joint", "joint49")),
    "cap4": (4, ("G0", "weight", "joint", "joint49")),
    "paced": (17, ("G0", "joint", "joint49")),
}


def signature(mode, n):
    cap, names = MODES[mode]
    return dict(mode=mode, budget_ms=cap, parents=n, methods=list(names),
                code={f.name: digest(f) for f in (
                      Path(__file__), SOURCE, Path(__file__).with_name("p12_runtime.py"),
                      Path(sys.modules["rolling"].__file__), Path(sys.modules["p11_physics"].__file__),
                      Path(sim.__file__), sim.SRC)},
                input=digest(WORK/"validation.npz"), numpy=np.__version__,
                python=platform.python_version(), flags=COMPILE,
                compiler=subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
                fields=list(FIELDS), hardware=False, calibration=False, omp_physics=4)


def run_block(env, lib, offset, cfg):
    n = len(cfg["methods"])
    traces = np.full((n,32,STEPS,len(FIELDS)), np.nan)
    truth = np.full((n,32,200), np.nan)
    ideal = truth.copy()
    ideal_actions = np.full((n,32,STEPS), -1, dtype=np.int32)
    for j in range(32):
        rng = np.random.default_rng([12121603, offset+j])
        for m in rng.permutation(n):
            method = TABLE[cfg["methods"][m]]
            a, q = episode(env, lib, offset+j, method, cfg["budget_ms"], paced=cfg["mode"]=="paced")
            traces[m,j] = a
            truth[m,j] = q
            if (a[:, FIELDS.index("status")] == 0).all():
                b, p = a, q
            else:
                # Missing outputs remain missing in the timed branch. Obtain
                # a distinct no-deadline trajectory for the offline comparison.
                b, p = episode(env, lib, offset+j, method, 17, ideal=True)
            ideal[m,j] = p
            ideal_actions[m,j] = b[:, FIELDS.index("chosen")]
    assert np.isfinite(ideal).all() and 0 <= ideal_actions.min() <= ideal_actions.max() < 7
    return dict(trace=traces, truth=truth, ideal=ideal, actions=ideal_actions)


def run(out, mode, n, resume):
    if mode == "paced" and n != 4:
        raise ValueError("paced pilot is the first 4 validation parents")
    out.mkdir(parents=True, exist_ok=True)
    cfg = signature(mode, n)
    info = dict(config=digest_bytes(encode(cfg)), status="running", mode=mode,
                parents=n, resume_command=" ".join(sys.argv+([] if resume else ["--resume"])))
    with heartbeat(out, info):
        manifest = out/"manifest.json"
        if manifest.exists() and digest(manifest) != info["config"]:
            raise ValueError("changed run configuration, use another output directory")
        atomic(manifest, encode(cfg))
        lib = library(out)
        env = setup(n)
        # Initialize the OpenMP pool and pre-touch the controller code.
        for name in ("joint", "joint49"):
            for j in range(4):
                episode(env, lib, j, TABLE[name], 17, ideal=True)
        parts = []
        for offset in range(0, n*8, 32):
            dest = out/f"block_{offset:04d}.npz"
            done = dest.with_suffix(".done")
            receipt = dict(config=info["config"], offset=offset, exit=0)
            if done.exists():
                if not resume or json.loads(done.read_bytes()) != dict(receipt, output=digest(dest)):
                    raise ValueError("incompatible output block")
            else:
                t = time.perf_counter()
                data = run_block(env, lib, offset, cfg)
                with dest.with_suffix(".partial").open("wb") as f:
                    np.savez(f, **data)
                dest.with_suffix(".partial").replace(dest)
                atomic(done, encode(dict(receipt, output=digest(dest))))
                print(mode, offset+32, "of", n*8, "histories", round(time.perf_counter()-t, 3),
                      "s per block", flush=True)
            parts.append(digest(dest))
            info["last_checkpoint"] = dest.name
        atomic(out/"prediction.lock.json", encode(dict(info, status="frozen", outputs=parts, exit=0)))


def digest_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=tuple(MODES), default="fixed")
    cli.add_argument("--parents", type=int, default=128, choices=(4,128))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    run(args.out, args.mode, args.parents, args.resume)
