"""AS-P12CE exact branch sharing and locked-policy Q development replication."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import numpy as np

from p12_runtime import (SOURCE, TABLE, STEPS, FIELDS, Plant, setup, sim, CUT, episode, digest)
import p12_runtime as runtime
from p12_run import signature
from study import atomic, encode, heartbeat, digest as sha

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.risk12.repeat import q_batch, Numpy
from tools.risk12.core import Q_ROOT, array_sha

CPP = SOURCE.with_name("p12_compact.cpp")
REPEAT = ("G0", "prior", "weight", "joint", "prior49", "weight49", "joint49")
SHARING = ("fast", "dense2", "fast2")
BATCH = 32


def libraries(work):
    sub = work / digest(SOURCE)[:16]
    sub.mkdir(exist_ok=True)
    runtime.SOURCE = CPP
    try:
        lib = runtime.library(sub)
    finally:
        runtime.SOURCE = SOURCE
    lib.p12_dense_expand.argtypes = [ct.c_void_p]
    lib.p12_dense_expand.restype = None
    lib.p12_counts.argtypes = [ct.c_void_p]
    lib.p12_counts.restype = None
    dense = SimpleNamespace(**{key: getattr(lib, key) for key in
                              ("p12_init","p12_prepare","p12_update","p12_drop","p12_snapshot")},
                            p12_expand=lib.p12_dense_expand)
    return lib, dense


def continuation(i):
    # Independent of the original verification histories, shared among
    # applications of one policy to the same parent/drive.
    rng = np.random.default_rng([Q_ROOT, 2, i//8, (i%8)//2])
    source = np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200))
    stale = np.diff(source, prepend=-1) == 0
    stale[:3], stale[3] = True, False
    return source, stale, rng.normal(0., .15, (200,2))


def rebuild(q_done, n):
    """Reconstruct only the independent development inputs specified by P12Q."""
    manifest = json.loads(q_done.read_bytes())
    assert manifest["exit"] == 0 and len(manifest["blocks"])==32 and n in (8,256)
    blocks = []
    for i, row in enumerate(manifest["blocks"][:n//8]):
        assert row["exit"] == 0 and row["Q"]==list(range(8*i,8*i+8))
        d = q_batch(sim, np.asarray(row["Q"]))
        assert array_sha(d["rx"], d["plan"], d["gain"], 1000*d["ref"]) == row["inputs"]
        blocks.append(d)
    raw = {k: np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    assert np.array_equal(raw["parent"], np.repeat(np.arange(n),8))
    return raw


def environment(q_done, n):
    raw = rebuild(q_done, n)
    # Exogenous scheduler is separate from the predictor. No true
    # parameter or future observation is passed to the controller.
    generator = FunctionType(sim.design.__code__, dict(vars(sim), np=Numpy()))
    feed = []
    for i in range(n):
        u, _, ref, _, _, _, rotation = generator(512+i)
        mask = slice(i*8, i*8+8)
        assert np.array_equal(u, raw["rx"][mask, :, 0])
        if i%4 == 3:
            tmp = raw["rx"][mask].copy()
            tmp[:, 177:, 1] = 1000.
            a, g = sim.menus(ref, 4, tmp, 0., rotation)
            np.testing.assert_array_equal(a, raw["plan"][mask])
            np.testing.assert_array_equal(g, raw["gain"][mask])
        for j in range(8):
            row = i*8+j
            h = raw["rx"][row]
            feed.append(((h[:CUT].copy(), raw["plan"][row].copy(), raw["gain"][row].copy(),
                          raw["ref"][row].copy(), u[j,CUT:].copy()), h[CUT:].copy()))
    physical = Plant.__new__(Plant)
    physical.x = raw["cut"]
    physical.p = raw["params"]
    physical.sensor = np.zeros((n*8, 3, 2))
    physical.source, physical.stale, physical.noise = map(np.stack,zip(*(continuation(i)
                                                            for i in range(n*8))))
    return feed, physical


def block(env, libs, start, names):
    count = len(names)
    trace = np.full((count, BATCH, STEPS, len(FIELDS)), np.nan)
    actual = np.full((count, BATCH, 200), np.nan)
    offline = np.zeros_like(actual)
    actions = np.zeros((count,BATCH,STEPS), np.int32)
    for j in range(BATCH):
        for col in np.random.default_rng([12121604, start+j]).permutation(count):
            name = names[col]
            method = TABLE["weight49" if name in SHARING else name]
            budget = 2 if name in ("dense2","fast2") else 17
            lib = libs[int(name=="dense2")]
            a, q = episode(env, lib, start+j, method, budget)
            trace[col,j] = a
            actual[col,j] = q
            if not (a[:, FIELDS.index("status")]==0).all():
                a, q = episode(env, lib, start+j, method, 17, ideal=True)
            actions[col,j] = a[:, FIELDS.index("chosen")]
            offline[col,j] = q
    assert np.isfinite(offline).all()
    if names == SHARING:
        for col in range(1,len(names)):
            np.testing.assert_array_equal(actions[col], actions[0])
            np.testing.assert_array_equal(offline[col], offline[0])
    return dict(trace=trace, truth=actual, ideal=offline, actions=actions)


def crosscheck(env, libs):
    # Same 4 x 49 x 3 moments, same indices and same state, including ties.
    for i in range(32):
        known, late = env[0][i]
        fast, dense = (runtime.Observer(lib, known, TABLE["weight49"]) for lib in libs)
        try:
            last = 0
            for tick in range(0,200,17):
                assert fast.prepare(tick,last) == dense.prepare(tick,last)
                fast.expand()
                dense.expand()
                for left, right in zip(fast.snapshot(49),dense.snapshot(49)):
                    np.testing.assert_array_equal(left,right)
                # Exercise a common arbitrary predecessor. Do not use
                # unobserved packet values to select a predecessor here.
                last = (tick//17+i)%7
        finally:
            fast.close()
            dense.close()
    print("PASS 32 histories x 12 cuts x 4 hypotheses x 49 triples", flush=True)


def run(cfg):
    repeat = cfg.mode=="repeat"
    if (repeat and cfg.q_done is None) or (not repeat and cfg.fixed is None):
        raise ValueError("provide the matching Q.done or frozen P12C fixed run")
    cfg.out.mkdir(exist_ok=True, parents=True)
    n = (8 if cfg.pilot else 256) if repeat else (4 if cfg.pilot else 128)
    names = REPEAT if repeat else SHARING
    manifest = signature("fixed", n)
    files = (CPP, Path(__file__), Path(sys.modules["tools.risk12.repeat"].__file__),
             Path(sys.modules["tools.risk12.core"].__file__))
    manifest["code"].update({f.name: digest(f) for f in files})
    manifest.update(mode=cfg.mode, methods=names,
                    limits_ms=[2 if a in ("dense2","fast2") else 17 for a in names])
    if repeat:
        manifest.update(input=digest(cfg.q_done), root=Q_ROOT)
    else:
        manifest["fixed_lock"] = digest(cfg.fixed/"prediction.lock.json")
        frozen = json.loads((cfg.fixed/"prediction.lock.json").read_bytes())
        spec = json.loads((cfg.fixed/"manifest.json").read_bytes())
        assert frozen["exit"] == 0 and digest(cfg.fixed/"manifest.json") == frozen["config"]
        assert spec["input"] == manifest["input"]
        assert all(manifest["code"][k] == v for k,v in spec["code"].items())
    status = dict(config=sha(encode(manifest)), status="running", parents=n)
    with heartbeat(cfg.out, status):
        source = cfg.out/"manifest.json"
        if source.exists() and digest(source) != status["config"]:
            raise ValueError("changed inputs, use a separate output directory")
        atomic(source, encode(manifest))
        libs = libraries(cfg.out)
        env = environment(cfg.q_done, n) if repeat else setup(n)
        crosscheck(env, libs)
        parts = []
        for offset in range(0, n*8, BATCH):
            path = cfg.out/f"block_{offset:04d}.npz"
            done = path.with_suffix(".done")
            expected = dict(config=status["config"], offset=offset, exit=0)
            if done.exists():
                if not cfg.resume or json.loads(done.read_bytes()) != dict(expected,output=digest(path)):
                    raise ValueError("changed block")
            else:
                stage = block(env, libs, offset, names)
                if not repeat:
                    old = cfg.fixed/path.name
                    assert digest(old) == frozen["outputs"][offset//BATCH]
                    with np.load(old, allow_pickle=False) as d:
                        m = spec["methods"].index("weight49")
                        for key in ("actions", "ideal"):
                            np.testing.assert_array_equal(stage[key][0], d[key][m])
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f, **stage)
                path.with_suffix(".partial").replace(path)
                atomic(done, encode(dict(expected, output=digest(path))))
            status["last_checkpoint"] = path.name
            parts.append(digest(path))
            print(cfg.mode, offset+BATCH, "of", n*8, flush=True)
        atomic(cfg.out/"prediction.lock.json", encode(dict(status, status="frozen", exit=0, outputs=parts)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("repeat","sharing"), required=True)
    cli.add_argument("--q-done", type=Path)
    cli.add_argument("--fixed", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--resume", action="store_true")
    run(cli.parse_args())
