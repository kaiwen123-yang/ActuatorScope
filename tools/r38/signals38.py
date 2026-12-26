"""R38D1: post hoc torque, state and action audit on 400 frozen R37 files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import os

import numpy as np
from scipy.stats import t

F = Path(os.environ["RUN"])/"r37/moments/fresh"
OUT = Path("experiments/r38")
P1 = ("mixed", "load", "rest", "move", "long", "exchange")
P2 = ("wave", "weighted", "joint_change", "unannounced")
METRICS = ("q_mrad", "shaft_Nm", "current_A")
PRIMARY = (*METRICS, "action_shaft_Nm", "interaction_shaft_Nm", "interaction_q_mrad")
OTHERS = ("port", "cloud", "gru37", "direct37", "equal", "composed")


def read(p):
    return json.loads(p.read_text())


def sig(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csvout(p, rows):
    with (OUT/p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rms(x, p1):
    # Match R37: P1 pools fixed candidates before RMS; P2 averages separate law RMS.
    if p1:
        return np.sqrt(np.square(x).mean((1, 2)))
    return np.sqrt(np.square(x).mean(2)).mean(1)


def arms(x):
    return .5*(x[0::2]+x[1::2])


def diff(x):
    return x[:, 1:]-x[:, :1]


def interact(x):
    y = diff(x)
    return y[1::2]-y[::2]


def one(tag):
    p1 = tag in P1
    ref = F/(tag+("_hidden.npz" if p1 else "_feedback.npz"))
    meta = read(F/f"{tag}_public.json")
    assert sig(F/f"{tag}_hidden.npz") == meta["hidden"]
    if not p1:
        r = read(ref.with_suffix(".json"))
        assert sig(ref) == r["sha"] and r["parent"] == meta["hidden"]
    key = "truth" if p1 else "sequence"
    with np.load(ref, allow_pickle=False) as z:
        truth = z[key][..., -3:].astype("d")
    assert truth.shape == ((2048, 8, 10, 3) if p1 else (1024, 3, 50, 3))
    truth[..., 0] *= 1e3
    models = defaultdict(list)
    count = 0
    for path in sorted((F/"pred").glob("*_"+tag+".npz")):
        stem = path.stem[:-(len(tag)+1)]
        name, seed = stem.rsplit("_", 1)
        if not seed.isdigit():
            continue
        head = F/"pred"/(stem+".json")
        locked = read(head)
        score = F/"score"/path.name
        manifest = read(F/"score"/head.name)
        assert sig(head) == manifest["lock"] and sig(score) == manifest["files"][tag]
        assert sig(path) == locked["files"][tag] == read(path.with_suffix(".json"))["sha"]
        with np.load(path, allow_pickle=False) as z:
            if p1:
                pred = z["wave"][..., 3:].astype("d")
            else:
                w = z["mass"].astype("d")
                assert np.max(abs(w.sum(1)-1.)) < 2e-6 and w.min() >= 0
                pred = np.einsum("bagtc,bg->batc", z["sequence"][..., 4:], w)
        pred[..., 0] *= 1e3
        if tag == "unannounced":
            # Floating-point implementation check, not an inference rule.
            np.testing.assert_allclose(pred[::2], pred[1::2], atol=2e-4, rtol=1e-5)
        err = pred-truth
        v = {}
        for label, value in [("", arms(rms(err, p1))), ("action_", arms(rms(diff(err), p1))),
                             ("interaction_", rms(interact(err), p1)), ("zero_", rms(interact(truth), p1)),
                             ("amplitude_", rms(interact(pred), p1)), ("first_", arms(rms(err[:, :, :1], p1)))]:
            for j, title in enumerate(METRICS):
                v[label+title] = value[:, j]
        with np.load(score, allow_pickle=False) as old:
            for dst, src in zip(METRICS, ("q", "shaft", "i") if p1 else ("q50", "shaft", "amps")):
                np.testing.assert_allclose(v[dst], old[src], atol=1e-9, rtol=1e-10)
        models[name].append(v)
        count += 1
    assert count == 40 and len(models) == 14, (tag, count)
    avg = {m: {k: np.mean([v[k] for v in versions], axis=0) for k in versions[0]}
           for m, versions in models.items()}
    records, paired = [], []
    n = len(truth)//2
    for name, row in avg.items():
        assert len(models[name]) == (1 if name == "cloud" else 3)
        assert all(len(x) == n and np.isfinite(x).all() for x in row.values())
        records.append(dict(group=tag, phase="P1" if p1 else "P2", model=name, parents=n,
                            seeds=len(models[name]), **{k:float(v.mean()) for k, v in row.items()}))
    family = len(OTHERS)*len(PRIMARY)*(len(P1)+len(P2))
    for op in OTHERS:
        for k in PRIMARY:
            x, b = avg["full"][k], avg[op][k]
            d = b-x
            margin = t.ppf(1-.025/family, n-1)*d.std(ddof=1)/np.sqrt(n)
            paired.append(dict(group=tag, other=op, metric=k, n=n, family=family, full=x.mean(),
                               reference=b.mean(), gain=d.mean(), low=d.mean()-margin, high=d.mean()+margin,
                               win=int((d>1e-10).sum()), loss=int((d < -1e-10).sum()),
                               worst=np.sort(d)[:int(np.ceil(n*.05))].mean()))
    return records, paired


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        allrows = list(pool.map(one, (*P1, *P2)))
    data, tests = ([v for pair in allrows for v in pair[i]] for i in (0, 1))
    csvout("signals.csv", data)
    csvout("signals_paired.csv", tests)
    print(len(data), len(tests))
