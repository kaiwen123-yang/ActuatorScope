"""Time-causal, within-platform development panel. No pooled cross-unit score."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .records import Record, require, sha


@dataclass
class Windows:
    key: str
    group: str
    meta: dict
    audit: dict
    seq: np.ndarray
    velocity: np.ndarray
    y: np.ndarray
    future_u: np.ndarray
    future_aux: np.ndarray
    plan: np.ndarray | None
    # The only residual target available to an online update at the next cut.
    realized: np.ndarray


def make(r: Record):
    t, q, u, aux = r.t, r.q, r.u, r.aux
    require(np.isfinite(np.c_[t, q, u, aux]).all(), r.key + " nonfinite")
    require(np.all(np.diff(t) >= 0), r.key + " nonmonotonic")
    # An event closes after the last record with that timestamp.
    keep = np.r_[np.diff(t) > 0, True]
    t, q, u, aux = (v[keep] for v in (t, q, u, aux))
    require(q.shape == u.shape, r.key + " dimensions")
    # Work in integer nanoseconds to avoid spuriously missing uniform knots.
    clock = np.rint((t - t[0])*1e9).astype(np.int64)
    require(np.all(np.diff(clock) > 0), r.key + " sub-nanosecond duplicates")
    dt = 20_000_000
    cuts = []
    i = np.searchsorted(clock, 8*dt)
    while i < len(t) and clock[i]+10*dt <= clock[-1]:
        cuts.append(i)
        i = np.searchsorted(clock, clock[i] + 10*dt)
    require(cuts, r.key + " too short")
    cuts = np.asarray(cuts)
    tc = clock[cuts, None]
    queries = tc + dt*np.arange(-8, 1)
    ix = np.searchsorted(clock, queries, side="right") - 1
    require(np.min(ix) >= 0 and np.all(clock[ix] <= queries) and np.all(ix[:, -1] == cuts),
            "history leakage")
    future = tc + dt*np.arange(10)
    uf = np.searchsorted(clock, future, side="right") - 1
    require(np.all(clock[uf] <= future) and np.all(uf[:, 0] == cuts), "prefix leakage")
    # No interpolation of input measurements. Truncating all future rows leaves indices unchanged.
    for j in (0, len(cuts)//2, len(cuts)-1):
        np.testing.assert_array_equal(ix[j],
                                      np.searchsorted(clock[:cuts[j]+1], queries[j], side="right")-1)
    hq, hu = q[ix], u[ix]
    seq = np.concatenate([np.diff(hq, axis=1), np.diff(hu, axis=1),
                          hq[:, 1:], hu[:, 1:], aux[ix][:, 1:]], axis=-1)
    velocity = (hq[:, -1] - hq[:, -5]) / ((clock[cuts]-clock[ix[:, -5]])*1e-9)[:, None]
    # Only labels use linear interpolation. Online corrections use the last available
    # sample at or before each previous label time, never its interpolation.
    grid = future + dt
    y = np.stack([np.interp(grid, clock, col) for col in q.T], axis=-1) - q[cuts, None]
    past = np.searchsorted(clock, grid, side="right")-1
    require(np.all(past[:-1, -1] <= cuts[1:]), "feedback timing")
    realized = q[past]-q[cuts, None]
    audit = dict(record=r.key, group=r.group, rows=len(keep), ties=int((~keep).sum()),
                 dt_med_ms=np.median(np.diff(t))*1000, dt_max_ms=np.max(np.diff(t))*1000,
                 cuts=len(cuts), axes=q.shape[1], sha256=r.digest,
                 input_sha256=sha(np.ascontiguousarray(u).tobytes()),
                 prefix_sha256=sha(seq.tobytes()), target_sha256=sha(y.tobytes()))
    return Windows(r.key, r.group, r.meta, audit, seq, velocity, y,
                   u[uf]-u[cuts, None], aux[uf]-aux[cuts, None],
                   None if r.reference is None else r.reference[keep][uf]-r.reference[keep][cuts, None],
                   realized)


def partitions(name, records):
    """Each split is independent. Never add split sizes as independent repetitions."""
    def hold(label, test, base=records):
        return label, [r for r in base if not test(r)], [r for r in base if test(r)]

    if name in ("omx", "so101"):
        for which in ("pick", "lift"):
            yield "to_" + which, [r for r in records if r.group in ("pick", "lift") and
                                  r.group != which and r.meta["part"] == "train"], [
                                      r for r in records if r.group == which and
                                      r.meta["part"] == "validation"]
        if name == "omx":
            for group in ("force_unlabeled", "force_sensor", "degrade"):
                yield "to_" + group, [r for r in records if r.group in ("pick", "lift")
                                       and r.meta["part"] == "train"], [
                                           r for r in records if r.group == group and
                                           r.meta["part"] == "validation"]
    elif name == "franka":
        yield hold("600g", lambda r: r.group == "600")
    elif name in ("xl330", "sts"):
        active = [r for r in records if r.meta["enabled"]]
        yield hold("gain", lambda r: r.meta["gain"] == (300 if name == "xl330" else 32), active)
        yield hold("load", lambda r: r.meta["mass"] == (.159 if name == "xl330" else 1.084), active)
        yield hold("motion", lambda r: r.group == ("steps" if name == "xl330" else "brutal"), active)
        yield hold("disable", lambda r: not r.meta["enabled"])
    elif name == "pace":
        yield hold("load", lambda r: r.group == "high_mass")
        yield hold("gain", lambda r: r.meta["gain"] == "p_250_d_10")
    elif name == "ur5":
        warm = [r for r in records if not r.group.startswith("cold")]
        yield hold("load", lambda r: r.group.endswith("45"), warm)
        yield hold("speed", lambda r: r.group.startswith("full"), warm)
        yield hold("cold", lambda r: r.group.startswith("cold"),
                   [r for r in records if r.group.endswith("45")])
    else:
        yield hold("source_split", lambda r: r.group != "source")


def cat(rows, key):
    return np.concatenate([getattr(r, key) for r in rows])


def ridge(x, y, z, lam=.001):
    scale = x.std(0)
    scale[scale < 1e-9] = 1
    x0, y0 = x.mean(0), y.mean(0)
    a = (x-x0)/scale
    coef = np.linalg.solve(a.T@a + len(a)*lam*np.eye(a.shape[1]), a.T@(y-y0))
    return ((z-x0)/scale)@coef + y0


def regress(train, test, spec, extra=None):
    n = train[0].y.shape[-1]
    def features(rows):
        x = cat(rows, "seq")
        diff = x[:, :, :2*n].reshape(len(x), -1)
        if spec == "diff":
            return diff
        tail = x[:, :, n*4:].reshape(len(x), -1)
        return np.column_stack((diff, x[:, -1, 2*n:4*n], tail))
    x, z = features(train), features(test)
    y = cat(train, "y")
    if extra is None:
        return ridge(x, y.reshape(len(y), -1), z).reshape(len(z), 10, n)
    a, b = cat(train, extra), cat(test, extra)
    out = []
    for h in range(10):
        # By construction, h=0 has no future input and h=9 can see up to 180 ms.
        u = np.column_stack((x, a[:, 1:h+1].reshape(len(x), -1)))
        v = np.column_stack((z, b[:, 1:h+1].reshape(len(z), -1)))
        out.append(ridge(u, y[:, h], v))
    return np.stack(out, axis=1)


def update(rows, forecasts):
    """Per-axis RLS on the residual gain. Only earlier, observed blocks contribute."""
    corrected = []
    start = 0
    for r in rows:
        pred = forecasts[start:start+len(r.seq)]
        start += len(pred)
        scale = np.zeros(pred.shape[2])
        info = np.full_like(scale, .01)
        out = []
        for x, y in zip(pred, r.realized):
            out.append(x*(1+scale))
            info = .98*info + (x*x).sum(0)
            scale += (x*(y-out[-1])).sum(0) / info
            scale = np.clip(scale, -.8, .8)
        corrected.append(np.stack(out))
        np.testing.assert_array_equal(out[0], pred[0])
    return np.concatenate(corrected)


def baselines(name, train, test):
    cv = cat(test, "velocity")[:, None, :]*np.arange(1, 11)[None, :, None]/50
    yield "history", "hold", np.zeros_like(cv)
    yield "history", "cv", cv
    diff = regress(train, test, "diff")
    full = regress(train, test, "full")
    yield "history", "diff", diff
    yield "history", "full", full
    yield "history", "full_rls", update(test, full)
    mode = "recorded_u" if name == "ced" else "recorded_goal"
    if name != "ced":
        yield mode, "translate", cat(test, "future_u")
    cond = regress(train, test, "full", "future_u")
    np.testing.assert_allclose(cond[:, 0], full[:, 0], atol=1e-9, rtol=0)
    yield mode, "prefix", cond
    yield mode, "prefix_rls", update(test, cond)
    if name == "emps":
        yield "nominal_train_plan", "prefix", regress(train, test, "full", "plan")
        yield "recorded_vir", "prefix", regress(train, test, "full", "future_aux")
    if name == "kr300":
        # Future motor torques are post hoc. Neither encoder ever enters this suffix.
        from dataclasses import replace
        only_torque = lambda rows: [replace(r, future_aux=r.future_aux[:, :, :6]) for r in rows]
        yield "recorded_tau", "prefix", regress(only_torque(train), only_torque(test),
                                                "full", "future_aux")


def score(name, split, train, test, mode, model, pred, seed=0):
    factor, unit = {"emps": (1000, "mm"), "ced": (1, "sensor")}.get(name, (1000, "mrad"))
    require(np.isfinite(pred).all() and pred.shape == cat(test, "y").shape, "bad forecasts")
    start = 0
    for r in test:
        n = len(r.y)
        err = (pred[start:start+n]-r.y)*factor
        start += n
        sq = (err**2).mean((1, 2))
        yield dict(dataset=name, split=split, access=mode, method=model, seed=seed,
                   record=r.key, group=r.group, unit=unit, train_records=len(train),
                   train_cuts=sum(len(s.y) for s in train), cuts=n, rmse=np.sqrt(sq.mean()),
                   p95=np.percentile(np.sqrt(sq), 95), end=np.sqrt((err[:, -1]**2).mean()))


def summarize(rows):
    groups = defaultdict(list)
    keys = ("dataset", "split", "access", "method", "seed", "unit", "train_records", "train_cuts")
    for item in rows:
        groups[tuple(item[k] for k in keys)].append(item)
    for key, group in sorted(groups.items()):
        require(len(set(r["record"] for r in group)) == len(group), "repeated score")
        yield dict(zip(keys, key)) | dict(
            records=len(group), cuts=sum(r["cuts"] for r in group),
            **{k: np.mean([r[k] for r in group]) for k in ("rmse", "p95", "end")})
