"""AS-P14Q CPU-only simulation: locked calibration, repeated one-shot evaluation and control."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from .gate import HERE, P, ROOT, calibrate, check, digest, fit_both, pin, read

FIELDS = ("rx","A","B","innovation","base","events","weight")


def atomic(path, **d):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **d)
    os.replace(temp, path)


def heartbeat(path, phase, step):
    stamp = path/"heartbeat.json"
    tmp = stamp.with_suffix(".tmp")
    tmp.write_text(f'{{"time":{time.time()},"phase":"{phase}","step":{step}}}', encoding="ascii")
    os.replace(tmp, stamp)


def native(work, weights, threshold):
    path = HERE/"guard.cpp"
    so = work/("guard_"+digest(path)[:16]+".so")
    if not so.exists():
        tmp = so.with_suffix(".tmp")
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-fPIC","-shared",str(path),
                        "-o",str(tmp)], check=True)
        os.replace(tmp, so)
    f = ct.CDLL(str(so)).gate49
    f.argtypes = [ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_double,ct.c_void_p]
    f.restype = ct.c_int
    w = np.ascontiguousarray(weights, dtype=np.float64)
    check(w.shape == (244,) and np.isfinite(w).all(), "score layout")
    report = np.zeros(3)
    wp, rp = w.ctypes.data, report.ctypes.data
    def invoke(task, gn, bill):
        if bill.dtype != np.float32 or not bill.flags.c_contiguous or bill.shape != (49,):
            raise ValueError("expected 49 contiguous FP32 costs")
        action = f(int(task), int(gn), bill.ctypes.data, wp, P["tie"], threshold, rp)
        if action < 0:
            raise ValueError("invalid task, action or prediction")
        return action, report[0], report[1]
    invoke.weights = w
    return invoke


class Context:
    def __init__(self, upstream, work):
        self.home, self.work = upstream, work
        work.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(upstream/"tools"))
        import torch
        import p13_menu_views as menu
        import p13_mismatch as mm
        from p13_views import Engine, Observer
        from p13_data import SelectedPlant
        from fork.p13_model import encode_inputs, costs

        torch.set_num_threads(1)
        check(not torch.cuda.is_available(), "mask GPUs for this job")
        self.torch, self.menu, self.observer, self.plant = torch, menu, Observer, SelectedPlant
        self.encode, self.costs = encode_inputs, costs
        self.engine = Engine(work/"build")
        menu.fam._LIB = self.engine.lib.rollout
        with mm.readers():
            self.net, meta, _ = mm.io.restore("bridge", P["bridge_seed"], "cpu")
        self.net.requires_grad_(False)
        old = read(upstream/"results/p13_switch_receipt.json")
        check(meta["hashes"]["last.pt"] == old["checkpoint"] and meta["config"]["steps"] == P["steps"],
              "wrong bridge endpoint")
        src = [HERE/key for key in ("run.py","guard.cpp","gate.py","roll.py")]
        self.signature = dict(code={p.name:digest(p) for p in src}, settings=P,
            checkpoint=meta["hashes"]["last.pt"], numpy=np.__version__, torch=str(torch.__version__),
            bridge_signature=mm.signature(), upstream=menu.tag("repeat")["source"],
            raw_hash=digest(upstream/"results/p13_locked_stats.npz"),
            seen_hash=digest(upstream/"results/p13_switch_stats.npz"),
            feedback_code=digest(upstream/"tools/deploy/p13_data.py"))
        self.frozen = pin(work/"protocol.lock", self.signature)
        path = work/"weights.npy"
        tag = work/"weights.done"
        if not tag.exists():
            weights = fit_both(upstream/"results")
            with (work/"weights.tmp").open("wb") as f:
                np.save(f, weights, allow_pickle=False)
            os.replace(work/"weights.tmp", path)
            pin(tag, dict(protocol=self.frozen, sha=digest(path), exit=0))
        check(read(tag) == dict(protocol=self.frozen, sha=digest(path), exit=0), "readout digest")
        self.weights = np.load(path, allow_pickle=False)
        print("frozen", self.frozen, digest(path), flush=True)

    def make(self, split, start, n):
        check(split in ("cal","evaluation"), "unknown split")
        if split == "evaluation":
            self.calibration()
        root = P[split]
        size = P["cal_parents"] if split == "cal" else P["parents"]
        check(start >= 0 and start+n <= size and n%4 == 0, "split range")
        with patch.dict(self.menu.SPLITS, {split:(root, size)}):
            d, u = self.menu.pack(start, n, split)
        check(not ((d["params"][:,8]==2) & (d["params"][:,9]==1)).any(), "reserved firmware")
        np.testing.assert_array_equal(d["parent"], np.arange(start,start+n).repeat(8))
        return d, u

    def proposals(self, observer, received, target):
        # Neither the plant nor any trajectory target labels enter the readout.
        observer.update(received)
        gn, signed = (int(v) for v in observer.indices[1:])
        f = observer.features()
        torch = self.torch
        tensors = {k:torch.as_tensor(f[k][None],dtype=torch.float32) for k in FIELDS}
        x = self.encode(tensors)
        delta,w = self.net(*x)
        ref = torch.as_tensor(target[None],dtype=torch.float32)
        bill = self.costs(x[2],delta,w,ref)[0].numpy().copy()
        check(np.isfinite(bill).all() and (bill >= 0).all(), "invalid bridge")
        return gn, signed, bill

    def first(self, rx, plan, gain, ref, committed):
        with self.observer(self.engine, rx[:P["cut"]], plan, gain, ref, committed, cut=P["cut"]) as m:
            m.prepare(0, 0)
            return self.proposals(m, rx[P["cut"]:], 1000*ref)

    def calibration(self):
        path = self.work/"calibration.lock"
        m = read(path)
        check(m["protocol"] == self.frozen and m["weights"] == digest(self.work/"weights.npy") and
              m["cal"] == digest(self.work/"cal"/"set.done"), "not calibrated")
        return m["limits"]


def collect(work, split):
    folder = work/split
    m = read(folder/"set.done")
    blocks = []
    for i, r in enumerate(m["blocks"]):
        p = folder/f"part_{i*8:04}.npz"
        check(r["exit"] == 0 and r["sha"] == digest(p) and r["start"] == i*8, "bad input")
        with np.load(p, allow_pickle=False) as data:
            blocks.append(dict(data))
    check(m["exit"] == 0 and len(blocks)*8 == m["parents"], "incomplete archive")
    return {k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}


def one_shot(ctx, split, pilot):
    folder = ctx.work/split
    folder.mkdir(exist_ok=True)
    limit = P["cal_parents"] if split == "cal" else P["parents"]
    key = ctx.frozen if split == "cal" else digest(ctx.work/"calibration.lock")
    pieces = []
    for start in range(0, 8 if pilot else limit, 8):
        p = folder/f"part_{start:04}.npz"
        tag = p.with_suffix(".done")
        if not tag.exists():
            t = time.monotonic()
            d, committed = ctx.make(split, start, 8)
            proposals = [ctx.first(*(d[k][i] for k in ("rx","plan","gain","ref")), committed[i])
                         for i in range(64)]
            gn, signed, bill = (np.stack(v) for v in zip(*proposals))
            check((gn >= 0).all() and (gn < 49).all() and (signed >= 0).all() and
                  (signed < 49).all(), "wrong proposals")
            # Only now compute evaluation targets. All proposed actions have already been fixed.
            y = ctx.menu.truth49(d)
            diag = ctx.menu.fam.simulate(d["cut"], d["params"], d["plan"], d["gain"])[0]
            np.testing.assert_array_equal(y[:, ::8], diag)
            h = y.reshape(64,7,7,200)
            check(np.all(h[:, :, :, :18] == h[:, :, :1, :18]), "two-stage prefix")
            actual = np.sqrt(np.mean((1000*y-1000*d["ref"][:,None])**2, axis=2))
            atomic(p, gn=gn, signed=signed, bill=bill, actual=actual, task=d["parent"]%4)
            pin(tag, dict(sha=digest(p), split=split, start=start, key=key, exit=0))
            print(split, start+8, round(time.monotonic()-t, 3), flush=True)
        m = read(tag)
        check(m == dict(sha=digest(p), split=split, start=start, key=key, exit=0), "checkpoint mismatch")
        pieces.append(m)
        heartbeat(folder, split, start+8)
    if pilot:
        return
    pin(folder/"set.done", dict(parents=limit, blocks=pieces, key=key, exit=0))
    if split == "cal":
        x = collect(ctx.work, split)
        limits = calibrate(x["gn"], x["bill"], x["actual"], x["task"], ctx.weights)
        key = pin(ctx.work/"calibration.lock", dict(protocol=ctx.frozen, weights=digest(ctx.work/"weights.npy"),
                                                    cal=digest(folder/"set.done"), limits=limits))
        print("calibrated", key, limits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("cal", "evaluation", "roll"))
    p.add_argument("--upstream", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and
          int(os.getenv("OMP_THREAD_LIMIT", "4")) <= 3 and int(os.getenv("AS_THREADS", "3")) <= 3,
          "set three-core CPU limits")
    runtime = Context(args.upstream, args.work)
    with runtime.torch.inference_mode():
        if args.stage == "roll":
            from .roll import closed
            closed(runtime, args.pilot)
        else:
            one_shot(runtime, args.stage, args.pilot)
    print("PASS", args.stage, "pilot" if args.pilot else "full", flush=True)
