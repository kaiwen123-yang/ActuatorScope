"""Post-lock Q/0..255 development replication with a disjoint random stream."""
import argparse
import sys
import time
from pathlib import Path
from types import FunctionType

import numpy as np

from .core import (Q_ROOT, SEEDS, array_sha, bank, choose, digest, json_read, pin, require, rms,
                   save_npz, write)
from .lock import UPSTREAM, locked, restore


class Random:
    """Keep P11's evaluation distribution and task strata, but not its random draws."""
    @staticmethod
    def default_rng(seed):
        require(len(seed) in (2, 3) and seed[0] == 111216 and 512 <= seed[1] < 768, "rng outside Q")
        return np.random.default_rng([Q_ROOT, int(seed[1])-512, *seed[2:]])


class Numpy:
    random = Random()

    def __getattr__(self, key):
        return getattr(np, key)


def q_batch(family, ids):
    # Isolate the two original functions. No monkey-patching of NumPy or the shared module.
    scope = dict(vars(family), np=Numpy())
    scope["design"] = FunctionType(family.design.__code__, scope)
    generate = FunctionType(family.batch.__code__, scope)
    require(np.all((ids >= 0) & (ids < 256)), "outside Q")
    d = generate(ids+512)
    d["parent"] -= 512
    require(not np.any((d["params"][:, 8] == 2) & (d["params"][:, 9] == 1)), "reserved controller")
    return d


def networks(source):
    import torch
    from fork.model import ForkFormer
    torch.set_num_threads(1)
    path = source/"train"/"score_20000"/"lock.json"
    require(digest(path) == UPSTREAM, "changed P11W")
    net = []
    for seed in SEEDS:
        row = next(m for m in json_read(path)["models"] if m["seed"] == seed and m["model"] == "fork")
        weights = source/"train"/f"fork_{seed}_20000"/"best.pt"
        require(digest(weights) == row["weights_sha"], "model changed")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        require(saved["step"] == row["best_step"], "wrong checkpoint")
        model = ForkFormer("fork").eval()
        model.load_state_dict(saved["model"])
        net.append(model)
    return net


def predict(models, rx, world, ref):
    import torch
    state = world["state"]/np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])
    # f80 is not read by the fork variant. No wide2 or private parameters needed.
    arrays = (rx[:, -120:], np.zeros((len(rx), 80)), state, world["score"][:, :4],
              world["innovation"], world["A"], world["B"], world["events"], 1000*world["base"][:, :4])
    tensors = [torch.from_numpy(np.ascontiguousarray(x, "f")) for x in arrays]
    with torch.inference_mode():
        y = [m(*tensors)[0].numpy().astype(float) for m in models]
    return [rms(v-ref[:, None]) for v in y], y


def check_cpu(source, models):
    with np.load(source/"family"/"validation.npz") as d:
        rx, ref = d["rx"][:32], d["ref"][:32]*1000
    with np.load(source/"family"/"validation_physics.npz") as d:
        world = {k:d[k][:32] for k in ("score", "state", "innovation", "A", "B", "events", "base")}
    costs, y = predict(models, rx, world, ref)
    diffs, changed = [], 0
    for seed, c, v in zip(SEEDS, costs, y, strict=True):
        with np.load(source/"train"/f"fork_{seed}_20000"/"validation.npz") as d:
            old = d["y"][:32].astype(float)
        diffs.append(float(np.max(np.abs(old-v))))
        changed += int((rms(old-ref[:, None]).argmin(1) != c.argmin(1)).sum())
    require(max(diffs)<.01 and changed == 0, "CPU versus cached GPU mismatch")
    return dict(histories=32, seeds=3, max_mrad=diffs, changed=changed)


def simulate_block(ids, family, phy, net, forest):
    d = q_batch(family, ids)
    ref = 1000*d["ref"]
    rx, plan, gain = d["rx"], d["plan"], d["gain"]
    m = phy.select(rx, "known", 8).reshape(len(rx), 8, 16)
    m[:, 0] = phy.refine(rx, m[:, 0])
    world = {}
    for k in range(8):
        if k < 4:
            entry = phy.tape(rx, m[:, k], plan, gain)
        else:
            s, _, r = phy.history(rx, m[:, k])
            entry = dict(base=family.simulate(s, m[:, k], plan, gain)[0], score=phy.norm(r))
        for key in ("base", "score", "state", "innovation", "A", "B", "events"):
            if key in entry:
                world.setdefault(key, []).append(entry[key])
    world = {k:np.stack(v, 1).astype("f") for k, v in world.items()}
    costs, _ = predict(net, rx, world, ref)
    proposed = choose(bank(world["base"], world["score"], ref), forest, costs)
    return proposed, rms(1000*d["labels"]-ref[:, None]), array_sha(rx, plan, gain, ref)


def run(source, work, code, n):
    # These checks precede all Q draws. Only the working directory can be written.
    locked(work)
    version = json_read(source/"family"/"train_physics.done")
    source_code = {x:digest(code/x) for x in (
        "p11_family.py", "p11_physics.py", "p11_step.cpp", "fork/model.py")}
    require(source_code["p11_family.py"] == version["source"] and
            source_code["p11_physics.py"] == version["code"], "changed simulator")
    require(source_code["p11_step.cpp"] == json_read(source/"family"/"train.done")["signature"][1],
            "changed C++ step")
    config = dict(policy=digest(work/"policy.lock"), source=source_code, root=Q_ROOT, first=0, count=256)
    key = pin(work/"Q.lock", config)
    sys.path.insert(0, str(code))
    import p11_family as family
    import p11_physics as phy
    family.WORK = work/"servo"
    forests, net = restore(work), networks(source)
    print("offline CPU", check_cpu(source, net), flush=True)
    q = work/"Q"
    q.mkdir(exist_ok=True)
    parts = []
    for start in range(0, n, 8):
        name = f"{start:03d}"
        f, target = q/(name+".npz"), q/(name+"_cost.npy")
        done = q/(name+".done")
        if not done.exists():
            proposals, truth, hist = simulate_block(np.arange(start, start+8), family, phy, net, forests)
            save_npz(f, **proposals)
            np.save(target, truth, allow_pickle=False)
            pin(done, dict(protocol=key, Q=list(range(start, start+8)), inputs=hist, forecast=digest(f),
                           truth=digest(target), exit=0))
            print("Q", start, "done", flush=True)
        m = json_read(done)
        require(m["protocol"] == key and m["exit"] == 0 and m["Q"] == list(range(start, start+8))
                and m["forecast"] == digest(f) and m["truth"] == digest(target), "damaged Q block")
        parts.append(m)
        write(work/"heartbeat", dict(phase="Q", parents=start+8, time=time.time()))
    if n == 256:
        pin(work/"Q.done", dict(protocol=key, blocks=parts, exit=0))
    print("verified Q", len(parts)*8, "parents", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--tools", type=Path, required=True)
    p.add_argument("--parents", type=int, choices=(8, 256), default=256)
    a = p.parse_args()
    run(a.source, a.work, a.tools, a.parents)
