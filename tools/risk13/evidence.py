"""P13Q. Collect fixed hypothesis-bank evidence and a historical ARX diagnostic."""
import argparse
import os
import sys
import time
from pathlib import Path
from types import FunctionType

import numpy as np

from tools.risk12.core import array_sha, digest, json_read, pin, require, rms, save_npz, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = dict(train=(0, 512), calibration=(640, 768), validation=(512, 640),
              Q=(0, 256), R=(0, 512))
ROOT_R = 13121671
BLOCK = 8
EXTERNAL = ("p11_family.py", "p11_physics.py", "p11_step.cpp", "p12_identify.py")


def import_simulation(path, work):
    sys.path.insert(0, str(path))
    import p11_family
    import p11_physics
    import p12_identify
    p11_family.WORK = work/"servo"
    return p11_family, p11_physics, p12_identify


def new_batch(family, ids, root):
    """For both streams, the low eight bits select the evaluation task generator."""
    require(root in (12121671, ROOT_R), "unregistered stream")
    require((ids >= 0).all() and (ids < (512 if root == ROOT_R else 256)).all(), "outside split")
    offset = 256*int(ids[0]//256)
    require((ids//256 == ids[0]//256).all(), "block crosses stream offsets")
    class Rng:
        @staticmethod
        def default_rng(seed):
            require(seed[0] == 111216 and 512 <= seed[1] <= 767, "wrong source RNG")
            return np.random.default_rng([root, offset+int(seed[1])-512, *seed[2:]])

    class Proxy:
        random = Rng()
        def __getattr__(self, attr):
            return getattr(np, attr)

    scope = dict(vars(family), np=Proxy())
    scope["design"] = FunctionType(family.design.__code__, scope)
    build = FunctionType(family.batch.__code__, scope)
    d = build(512+ids-offset)
    require(not np.any((d["params"][:, 8] == 2) & (d["params"][:, 9] == 1)), "reserved servo")
    d["parent"] += offset-512
    require(np.array_equal(d["parent"], ids.repeat(8)), "wrong parent sequence")
    return d


def arx(rx):
    """Per-history direct dx/current ARX. No label, model hypothesis or action is used."""
    # A measurement is carried forward only after it is available. No future packets.
    x = np.arange(240)
    valid = (rx[:, :, 4] == 0) & (rx[:, :, 3] >= 0)
    last = np.maximum.accumulate(np.where(valid, x, -1), axis=1)
    t = np.arange(3, 240, 4)
    ix = last[:, t]
    # A missing first point is represented by the first sent position and zero current.
    q, i = rx[np.arange(len(rx))[:, None], ix.clip(min=0)][:, :, [1, 5]].transpose(2, 0, 1)
    q = np.where(ix >= 0, q, rx[:, :1, 0])
    i = np.where(ix >= 0, i, 0.)
    u = rx[:, t, 0]
    def features(q, i, u):
        return np.stack([(u[:, -1]-q[:, -1])*10, np.diff(q, axis=1)[:, -1]*100,
                         np.diff(q, axis=1)[:, -2]*100, i[:, -1]/4, i[:, -2]/4,
                         np.diff(u, axis=1)[:, -1]*10, np.diff(u, axis=1)[:, -2]*10,
                         np.ones(len(q))], axis=1)
    a = np.stack([features(q[:, k-2:k+1], i[:, k-2:k+1], u[:, k-2:k+1])
                  for k in range(2, 49)], axis=1)
    b = np.stack([np.diff(q[:, 2:50], axis=1)*100, i[:, 3:50]/4], axis=2)
    at = a.transpose(0, 2, 1)
    w = np.linalg.solve(at@a + .05*np.eye(a.shape[2]), at@b)
    # The entire final 40 ms subwindow is rolled out under actually sent history commands.
    pred_q, pred_i = q[:, :50].copy(), i[:, :50].copy()
    for k in range(50, 60):
        f = features(pred_q[:, -3:], pred_i[:, -3:], u[:, k-3:k])
        pred = np.einsum("nd,ndj->nj", f, w)
        pred_q = np.c_[pred_q, pred_q[:, -1]+np.clip(pred[:, 0]/100, -.12, .12)]
        pred_i = np.c_[pred_i, np.clip(pred[:, 1]*4, -10, 10)]
    return np.column_stack((rms(q[:, 50:]-pred_q[:, 50:])*1000,
                            rms(i[:, 50:]-pred_i[:, 50:]), rms(u-q)*1000,
                            np.max(np.abs(i), axis=1), rms(np.diff(i, axis=1)),
                            rms(np.diff(q, axis=1))*1000, rms(np.diff(u, axis=1))*1000,
                            (a@w-b).std((1, 2)), valid.mean(1)))


def estimates(h, plan, gain, ref, modules):
    """Observed history and pre-specified commands only. Never accept simulated parameters."""
    fam, phy, identify = modules
    n = len(h)
    p = phy.catalog("known")
    require(len(p) == 96, "different catalogue")
    # Stable rank within each discrete structure/acceleration cell.
    scores = np.stack([phy.norm(phy.history(h, np.broadcast_to(r, (n, 16)))[2]) for r in p], axis=1)
    primary = p[np.argsort(scores, axis=1, kind="stable")[:, :8]]
    primary[:, 0] = phy.refine(h, primary[:, 0])
    cells = []
    for mode in range(3):
        for acc in (1250., 5000., 1.e8):
            candidates = np.flatnonzero((p[:, 8] == mode) & (p[:, 12] == acc))
            require(len(candidates), "empty cell")
            cells.append(p[candidates[scores[:, candidates].argmin(1)]])
    expanded = np.concatenate([primary[:, :4], np.stack(cells, axis=1)], axis=1)
    refined = identify.improve(np.repeat(h, 13, 0), expanded.reshape(-1, 16), steps=6)
    bank = np.concatenate([primary, refined.reshape(n, 13, 16)], axis=1)
    dup = lambda a: np.repeat(a, 21, axis=0)
    pars = bank.reshape(-1, 16)
    state, _, residual = phy.history(dup(h), pars)
    y = fam.simulate(state, pars, dup(plan), dup(gain))[0].reshape(n, 21, 7, 200)
    e = phy.norm(residual).reshape(n, 21)
    # Match the precision of the published cost8 cache, retain GN4/D9 in double.
    y[:, :8] = y[:, :8].astype("f")
    e[:, :8] = e[:, :8].astype("f")
    cost = rms(y*1000-ref[:, None, None]*1000)
    discrepancy = rms(y-y[:, :1])*1000
    return dict(cost=cost, score=e, branch=discrepancy, gain=gain, arx=arx(h))


def sources(code, src):
    receipt = json_read(ROOT/"results/p12_risk_receipt.json")
    files = {f:digest(code/f) for f in EXTERNAL}
    for f in ("p11_family.py", "p11_physics.py", "p11_step.cpp"):
        require(files[f] == receipt["Q"]["source"][f], "different simulator")
    inputs = receipt["protocol"]["inputs"]
    for split in ("train", "validation", "calibration"):
        require(digest(src/f"{split}.npz") == inputs[split][0], "changed input bytes")
    return dict(generator=files, code=digest(Path(__file__)), numpy=np.__version__,
                inputs=inputs, root=ROOT_R, splits=SPLITS, block=BLOCK,
                prior=digest(ROOT/"results/p12_risk_receipt.json"))


def load_visible(work, split, labels=False):
    path = work/split
    tag = json_read(path/"set.done")
    lo, hi = SPLITS[split]
    require(tag["exit"] == 0 and tag["input"] == digest(work/"input.lock")
            and len(tag["blocks"]) == (hi-lo)//BLOCK, "missing blocks")
    parts = []
    for j, record in enumerate(tag["blocks"]):
        key = "label" if labels else "evidence"
        data = path/f"{j*BLOCK+lo:04d}_{key}.npz"
        require(digest(data) == record[key] and record["exit"] == 0, "block mismatch")
        with np.load(data, allow_pickle=False) as d:
            parts.append(dict(d))
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}


def generate(split, work, source, code, modules, pilot=False):
    if split == "R":
        from .model import check_lock
        check_lock(work)
        require(not pilot or (work/"policy.lock").is_file(), "unfrozen policy")
        policy = digest(work/"policy.lock")
    else:
        policy = "development"
    spec = json_read(work/"input.lock")
    path = work/split
    path.mkdir(exist_ok=True)
    receipt = json_read(ROOT/"results/p12_risk_receipt.json")
    lo, hi = SPLITS[split]
    if pilot:
        hi = lo+BLOCK
    parts = []
    raw = None
    for begin in range(lo, hi, BLOCK):
        configuration = dict(input=digest(work/"input.lock"), split=split, policy=policy, start=begin)
        tag = path/f"{begin:04d}.done"
        a, b = [path/f"{begin:04d}_{key}.npz" for key in ("evidence", "label")]
        if not tag.exists():
            ix = np.arange(begin, begin+BLOCK)
            sl = slice((begin-lo)*8, (begin-lo+BLOCK)*8)
            if split in ("Q", "R"):
                data = new_batch(modules[0], ix, ROOT_R if split == "R" else 12121671)
            else:
                if raw is None:
                    with np.load(source/f"{split}.npz", allow_pickle=False) as d:
                        raw = {k:d[k] for k in ("parent", "rx", "plan", "gain", "ref", "labels")}
                data = {k:v[sl] for k, v in raw.items()}
            require(np.array_equal(data["parent"], ix.repeat(8)), "parent index")
            h, plan, gain, ref = [data[k] for k in ("rx", "plan", "gain", "ref")]
            origin = array_sha(h, plan, gain, ref*1000)
            if split == "Q":
                require(origin == receipt["Q_blocks"][begin//BLOCK]["inputs"], "P12Q replay")
            t = time.monotonic()
            stats = estimates(h, plan, gain, ref, modules)
            require(all(np.isfinite(x).all() for x in stats.values()), "unstable forecast")
            save_npz(a, **stats)
            save_npz(b, J=rms(data["labels"]*1000-ref[:, None]*1000))
            pin(tag, dict(config=configuration, origin=origin, evidence=digest(a), label=digest(b), exit=0))
            print(split, begin+BLOCK, "parents", round(time.monotonic()-t, 2), "s", flush=True)
        m = json_read(tag)
        require(m["config"] == configuration and m["exit"] == 0 and m["evidence"] == digest(a)
                and m["label"] == digest(b), "different cached block")
        parts.append(m)
        write(path/"heartbeat.json", dict(step=begin+BLOCK, time=time.time(), policy=policy))
    if not pilot:
        pin(path/"set.done", dict(input=digest(work/"input.lock"), blocks=parts, exit=0))
    print("PASS", split, len(parts), "blocks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Read-only P11 family folder")
    p.add_argument("--tools", type=Path, default=ROOT/"tools")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    require(1 <= int(os.environ.get("AS_THREADS", "3")) <= 3, "set AS_THREADS to 1–3")
    args.work.mkdir(parents=True, exist_ok=True)
    pin(args.work/"input.lock", sources(args.tools, args.source))
    modules = import_simulation(args.tools, args.work)
    for split in args.splits:
        generate(split, args.work, args.source, args.tools, modules, args.pilot)
