"""Score a frozen AS-P11R run. Without --run, recompute from public parent rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from study import atomic, csv_bytes, digest, encode

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (5101, 5102, 5103)
PHYSICAL = ("anchor", "G0", "bank4")
LEARNED = ("fork", "transformer", "blind")
METRICS = ("rolling", "first", "peak", "single_best", "switches", "replaced_ticks", "changed")


def rms(x):
    return 1000*np.mean(x*x, axis=-1)**.5


def read_frozen(run):
    lock = json.loads((run/"prediction.lock.json").read_bytes())
    source = (run/"config.json").read_bytes()
    cfg = json.loads(source)
    assert lock["config"] == digest(source) and lock["status"] == "frozen" and lock["exit"] == 0
    paths = [run/f"part_{i:04d}.npz" for i in range(0, cfg["parents"]*8, 32)]
    assert lock["parts"] == [digest(p.read_bytes()) for p in paths]
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            parts.append({k: f[k] for k in f.files})
    outputs = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    return cfg, outputs, digest(encode(lock))


def audit(cfg, outputs):
    # The simulator is imported only on a full rerun. Table checks have no
    # access to the simulator, labels, model cache or original environment.
    import sys
    sys.path.insert(0, str(ROOT/"tools"))
    from p11_family import SRC, WORK, load, digest as file_sha, simulate

    n = cfg["parents"]*8
    assert cfg["data_sha"] == file_sha(WORK/"validation.npz")
    assert cfg["source"]["p11_step.cpp"] == file_sha(SRC)
    raw = load("validation", private=True)
    names = cfg["policies"]
    ref = raw["ref"][:n]
    action = outputs["choice"]
    q = outputs["trajectory"]
    assert action.shape == (n, len(names), 12) and action.min() >= 0 and action.max() < 7
    assert q.shape == (n, len(names), 200) and np.isfinite(q).all()
    labels = raw["labels"][:n]
    np.testing.assert_array_equal(q[:, names.index("anchor")], labels[:, 0])
    for seed in SEEDS:
        name = f"fork_{seed}"
        np.testing.assert_array_equal(action[:, names.index(name), 0],
                                      action[:, names.index(name+"_blind"), 0])
    # Independently drive every selected sequence from the same hidden cut,
    # without coalescing prefixes. This cannot update any submitted choice.
    x = np.repeat(raw["cut"][:n], len(names), axis=0)
    p = np.repeat(raw["params"][:n], len(names), axis=0)
    replacements = np.zeros(action.shape[:2], dtype=int)
    i = np.arange(n)[:, None]
    j0 = action[:, :, 0]
    for k, t in enumerate(range(0, 200, 17)):
        j = action[:, :, k]
        u = raw["plan"][i, j, t:t+17]
        g = raw["gain"][i, j]
        replacements += ((raw["plan"][i, j0, t] != u[..., 0]) | (raw["gain"][i, j0] != g))
        y, end, _ = simulate(x, p, u.reshape(-1, 1, u.shape[-1]), g.reshape(-1, 1))
        x = end[:, 0]
        np.testing.assert_array_equal(y.reshape(n, len(names), -1), q[:, :, t:t+17])
    baseline = labels[i, j0]
    eq = replacements == 0
    np.testing.assert_array_equal(q[eq], baseline[eq])
    scores = dict(rolling=rms(q-ref[:, None]), first=rms(baseline-ref[:, None]),
                  peak=1000*np.abs(q-ref[:, None]).max(-1),
                  single_best=np.broadcast_to(rms(labels-ref[:, None]).min(1, keepdims=True), eq.shape),
                  switches=(np.diff(action, axis=-1) != 0).sum(-1), replaced_ticks=replacements,
                  changed=~eq)
    rows = []
    for j, name in enumerate(names):
        if name in PHYSICAL:
            family, seed = name, "NA"
        else:
            parts = name.split("_")
            family, seed = ("blind" if len(parts) == 3 else parts[0]), parts[1]
        stats = {k: x[:, j].reshape(-1, 8).mean(1) for k, x in scores.items()}
        for h in range(n//8):
            rows.append(dict(method=family, seed=seed, parent=h+512, task=h%4+1,
                             histories=8, **{k: v[h] for k, v in stats.items()}))
    return rows


def report(rows):
    tables = {}
    for method in (*PHYSICAL, *LEARNED):
        seeds = ["NA"] if method in PHYSICAL else [str(s) for s in SEEDS]
        by_seed = []
        for seed in seeds:
            group = [r for r in rows if r["method"] == method and str(r["seed"]) == seed]
            ids = list(range(512, 512+len(group)))
            assert [int(r["parent"]) for r in group] == ids
            assert all(int(r["histories"]) == 8 and int(r["task"]) == i % 4+1
                       for i, r in enumerate(group))
            x = np.array([[float(r[k]) for k in METRICS] for r in group])
            assert np.isfinite(x).all() and (x >= 0.).all() and (x[:, 6] <= 1.).all()
            tables[method, seed] = x
            by_seed.append(x)
        if method in LEARNED:
            tables[method, "mean"] = np.mean(by_seed, 0)
    n = len(tables["anchor", "NA"])
    assert len(rows) == n*12 and n in (4, 128)
    rng = np.random.default_rng(111217)
    result = []
    for task in range(5):
        mask = np.arange(n) % 4 == task-1 if task else np.ones(n, dtype=bool)
        count = int(mask.sum())
        draws = rng.integers(count, size=(10000, count))
        for (name, seed), table in tables.items():
            stats = table[mask]
            base = tables["anchor", "NA"][mask, 0]
            g0 = tables["G0", "NA"][mask, 0]
            bank = tables["bank4", "NA"][mask, 0]
            r = dict(task=task, method=name, seed=seed, parents=count, histories=count*8,
                     decisions=count*8*12, **dict(zip(METRICS, stats.mean(0))))
            for tag, against in (("first", stats[:, 1]), ("anchor", base), ("G0", g0),
                                 ("bank4", bank), ("transformer", None), ("blind", None)):
                if against is None and name in LEARNED:
                    against = tables[tag, seed][mask, 0]
                if against is None:
                    low = high = mean = better = "NA"
                else:
                    delta = stats[:, 0] - against
                    low, high = np.quantile(delta[draws].mean(1), [.025, .975])
                    mean = delta.mean()
                    better = int((delta < -1.e-7).sum())
                for key, value in zip(("d", "lo", "hi", "better"), (mean, low, high, better)):
                    r[key + "_" + tag] = value
            result.append(r)
    return result


def validate(folder, steps):
    def read(suffix):
        with (folder/f"p11_control_rolling{steps}{suffix}.csv").open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    data = read("_parents")
    pub = read("")
    receipt_path = folder/f"p11_control_rolling{steps}_receipt.json"
    if receipt_path.exists():
        meta = json.loads(receipt_path.read_bytes())
        assert meta["steps"] == steps and meta["feedback"] == "simulated"
        assert len(meta["checkpoints"]) == 6 and len(meta["groups"]) == 12
        assert meta["decisions"] == len(data)*8*12 and meta["audited_trajectories"] == len(data)*8
        for suffix in ("", "_parents"):
            path = folder / f"p11_control_rolling{steps}{suffix}.csv"
            assert digest(path.read_bytes().replace(b"\r\n", b"\n")) == meta["outputs"][path.name]
    rebuild = report(data)
    assert len(pub) == len(rebuild) == 75
    for a, b in zip(pub, rebuild):
        assert set(a) == set(b)
        for key, value in b.items():
            if isinstance(value, str):
                assert a[key] == value
            else:
                np.testing.assert_allclose(float(a[key]), value, atol=1.e-8, rtol=1.e-8, err_msg=key)
    print("PASS", len(data), "parent rows,", len(pub), "summary rows,", steps, "updates.")


def main(args):
    if args.run is None:
        validate(ROOT/"results", args.steps)
        if args.steps == 20000:
            with (ROOT/"results/p11_control_pipeline.csv").open(encoding="utf8") as f:
                t = {r["stage"]: r for r in csv.DictReader(f)}
            r = t["fork_ms"]
            assert int(r["accepted"]) + int(r["no_output"]) == int(r["histories"]) == 1024
            assert sum(int(r[k]) for k in ("early_only", "full_G0", "timely_fork")) == int(r["accepted"])
            assert int(r["over1"]) + int(r["timely_fork"]) == 1024
            assert int(t["early_ms"]["over1"]) == int(r["no_output"])
            if int(r["no_output"]):
                assert r["total_tracking_mrad"] == "NA"
            with (ROOT/"results/p11_control_fork20000.csv").open(encoding="utf8") as f:
                ort = list(csv.DictReader(f))[-1]
            assert int(ort["cases"]) == 1024 and ort["choices_changed"] == r["flips"]
            np.testing.assert_allclose(float(ort["qmax_mrad"]), float(r["max_q_mrad"]), atol=1.e-8)
            print("PASS integrated export, deadline and unavailable-output counts.")
        return
    cfg, y, lock = read_frozen(args.run)
    assert cfg["steps"] == args.steps
    rows = audit(cfg, y)
    results = report(rows)
    prefix = f"p11_control_rolling{cfg['steps']}"
    files = {prefix+".csv": csv_bytes(results), prefix+"_parents.csv": csv_bytes(rows)}
    for key, payload in files.items():
        atomic(args.run/key, payload)
    validate(args.run, cfg["steps"])
    counts = y["groups"].reshape(-1, 12).sum(0)
    trace = dict(steps=cfg["steps"], parents=cfg["parents"], prediction_lock=lock,
                 feedback="simulated", validation_sha256=cfg["data_sha"],
                 checkpoints=cfg["checkpoint_sha256"], groups=counts.tolist(),
                 audited_trajectories=len(rows)*8, decisions=len(rows)*8*12,
                 outputs={k: digest(v) for k, v in files.items()})
    atomic(args.run/(prefix+"_receipt.json"), encode(trace))
    print(trace, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--steps", type=int, default=2500)
    main(cli.parse_args())
