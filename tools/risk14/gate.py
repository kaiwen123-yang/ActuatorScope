"""P14Q. A linear-time, task-aware decision rule between two already formed 49-plan bids."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT/"results"
P = dict(bridge_seed=5101, train=13121692, old=13121695, cal=14121671, evaluation=14121672,
         cal_parents=128, parents=512, loop_parents=64, cut=200, decisions=12, ridge=100.,
         tie=.05, harm=1., absolute=5., rank=117, penalty=3., bonus=2., clip=10., eps=1e-8,
         draws=10000, bootstrap=111217, steps=1280, ticks=100000)
LOOP = ("gn", "bridge_first", "guard_first", "bridge", "guard")


def check(v, note):
    if not v:
        raise ValueError(note)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(d):
    return json.dumps(d, allow_nan=False, sort_keys=True)


def pin(path, obj):
    s = dump(obj)
    if path.exists():
        check(path.read_text(encoding="utf-8") == s, f"stale receipt {path.name}")
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(s)
    return digest(path)


def pick(x, a):
    return x[np.arange(len(a)), a]


def features(gn, bill, task):
    """Same visible quantities as P13QS. Explicit incoming task, no episode ID."""
    n = len(gn)
    check(bill.shape == (n,49) and np.all((task >= 0) & (task < 4)), "menu/known task")
    b = bill.argmin(1)
    gap = pick(bill, gn)-pick(bill, b)
    rel = np.log1p(np.maximum(0., bill.astype(float)-bill.min(1, keepdims=True)))
    grid = rel.reshape(n,7,7)
    t = np.eye(4)[task]
    codes = np.concatenate([np.eye(7)[k] for k in (gn//7,b//7,gn%7,b%7)], 1)
    current = pick(rel, gn)
    z = np.column_stack((current, np.sqrt(current), np.log1p(bill.min(1).astype(float)),
                         rel.mean(1), rel.max(1), np.partition(rel, 1, axis=1)[:,1],
                         grid.min(2).mean(1), grid.min(1).mean(1), (gn//7 != b//7), (gn%7 != b%7)))
    basic = np.column_stack((codes, z))
    return b, gap, np.column_stack((t, basic, rel, (t[:, :, None]*basic[:, None]).reshape(n,-1)))


def fit(archive, legacy=False):
    """Only the older development fold, same switch rows, two fixed targets."""
    gn = archive["R_pick"][:,0].astype(int)
    bill = archive["R_bridge"].astype(float)
    actual = archive["R_actual"].astype(float)
    check(len(gn) == 8192 and actual.shape == bill.shape, "training population")
    b, _, x = features(gn, bill, np.arange(len(gn))//8%4)
    np.testing.assert_array_equal(b, archive["R_pick"][:,2])
    mask = gn != b
    delta = pick(actual, gn)-pick(actual, b)
    if legacy:
        value = np.sign(delta)*np.log1p(np.abs(delta))
    else:
        reg = actual-actual.min(1, keepdims=True)
        extra = (pick(reg, gn)>P["absolute"]).astype(float)-(pick(reg, b)>P["absolute"])
        value = np.clip(delta, -P["clip"], P["clip"])-P["penalty"]*(delta < -P["harm"])+P["bonus"]*extra
    x, y = x[mask], value[mask]
    mean, sigma = x.mean(0), x.std(0).clip(.05)
    a = (x-mean)/sigma
    beta = np.linalg.solve(a.T@a+P["ridge"]*np.eye(a.shape[1]), a.T@(y-y.mean()))
    # No allocation or normalization by a batch is needed online.
    w = beta/sigma
    return np.r_[w, y.mean()-mean@w]


def fit_both(results):
    old = results/"p13_locked_stats.npz"
    check(read(results/"p13_locked_receipt.json")["output"] == digest(old), "training inputs")
    with np.load(old, allow_pickle=False) as z:
        check(z["labels"][:3].tolist() == ["gn","signed","bridge_5101"], "network seed")
        return np.stack([fit(z, True), fit(z)])


def scores(gn, bill, task, weights):
    b, gap, x = features(gn, bill.astype(float), task)
    return b, gap, x@weights[:,:-1].T+weights[:,-1]


def calibrate(gn, bill, labels, task, weights):
    check(len(gn)==P["cal_parents"]*8, "calibration size")
    b, gap, s = scores(gn, bill, task, weights)
    cost_g, cost_b = pick(labels,gn), pick(labels,b)
    worse = cost_b-cost_g > P["harm"]
    g5 = cost_g-labels.min(1) > P["absolute"]
    b5 = cost_b-labels.min(1) > P["absolute"]
    eligible = (gn!=b) & (gap>P["tie"])
    def cutoff(mask, score):
        worst = np.where(mask, np.maximum(score,0.), 0.).reshape(-1,8).max(1)
        return float(np.sort(worst)[P["rank"]-1])
    return dict(guard=cutoff(eligible & (worse | (b5 & ~g5)), s[:,1]),
                strict=cutoff(eligible & (worse | b5), s[:,1]),
                relative=cutoff(eligible & worse, s[:,1]),
                old_recal=cutoff((gn!=b) & worse, s[:,0]))


def decisions(gn, signed, bill, task, weights, limits):
    b, gap, s = scores(gn, bill, task, weights)
    tie_free = gap>P["tie"]
    choose = lambda take: np.where(take,b,gn)
    return dict(gn=gn, signed=signed, bridge=b, legacy=choose(s[:,0]>0),
                old_recal=choose(s[:,0]>limits["old_recal"]), margin=choose(tie_free),
                legacy_margin=choose(tie_free & (s[:,0]>0)), risk_raw=choose(s[:,1]>0),
                risk_margin=choose(tie_free & (s[:,1]>0)),
                relative=choose(tie_free & (s[:,1]>limits["relative"])),
                strict=choose(tie_free & (s[:,1]>limits["strict"])),
                guard=choose(tie_free & (s[:,1]>limits["guard"])))
