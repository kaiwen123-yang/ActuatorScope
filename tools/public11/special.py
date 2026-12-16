"""Separate tasks with non-comparable output units and information sets."""
import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

from .panel import ridge
from .records import checked, kr300, require, sha


def repeated(root):
    groups = defaultdict(list)
    for r in kr300(root):
        groups[r.meta["parent"]].append(r)
    require(len(groups) == 36, "KR300 unique groups")
    for parent, (a, b) in sorted(groups.items()):
        np.testing.assert_array_equal(a.u, b.u)
        def rms(x):
            return np.sqrt(np.mean(x*x))*1000
        yield dict(parent=parent, role=a.group, samples=len(a.t), max_reference_difference=0,
                   repeat_rms_mrad=rms(a.q-b.q), repeat_main_rms_mrad=rms(a.q[:, :3]-b.q[:, :3]),
                   motor_secondary_r1_mrad=rms(a.aux[:, 6:]),
                   motor_secondary_r2_mrad=rms(b.aux[:, 6:]))


def emps_physics(root):
    """Approximate IDIM-LS in SciPy and score an independent causal forward implementation."""
    b = checked(root / "emps_g.zip", "f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        tr, ev = [loadmat(io.BytesIO(z.read(p)), simplify_cells=True)
                  for p in ("DATA_EMPS.mat", "DATA_EMPS_PULSES.mat")]

    def inverse(d):
        # Zero-phase derivatives are for offline inverse identification only.
        q = signal.filtfilt(*signal.butter(4, .2), d["qm"], padlen=12)
        v = np.gradient(q)*1000
        a = np.gradient(v)*1000
        raw = np.c_[a, v, np.sign(v), np.ones_like(v), d["gtau"]*d["vir"]][49:]
        dec = signal.filtfilt(*signal.cheby1(8, .05, .08), raw, axis=0, padlen=24)[::10]
        return dec[:, :4], dec[:, -1]

    x, y = inverse(tr)
    mass, fv, fc, offset = beta = np.linalg.lstsq(x, y, rcond=None)[0]
    require(mass > 0 and fv >= 0 and fc >= 0, "EMPS inverse fit")
    for part, record in (("train", tr), ("pulse", ev)):
        x, y = inverse(record)
        yield dict(task="inverse", sequence=part, access="offline_derivatives", method="IDIM_LS",
                   n=len(y), unit="relative_percent", score=100*np.linalg.norm(y-x@beta)/np.linalg.norm(y),
                   mass=mass, fv=fv, fc=fc, offset=offset)
    require(np.max(np.abs(tr["qg"]-ev["qg"])) < 1e-12, "unmatched nominal plan")
    idx = np.arange(160, len(ev["qm"])-200, 200)
    target = ev["qm"][idx[:, None]+np.arange(20, 201, 20)]
    for access in ("history", "nominal_train_plan", "recorded_vir"):
        # These are separate input budgets. Pulse labels never enter the rollout.
        for friction in (False, True):
            q = ev["qm"][idx].copy()
            p, pp = ev["qm"][idx-1], ev["qm"][idx-2]
            v = 500*(q-pp)
            out = []
            for h in range(200):
                if access == "recorded_vir":
                    voltage = ev["vir"][idx+h]
                else:
                    g = ev["qg"][idx] if access == "history" else tr["qg"][idx+h]
                    voltage = np.clip(tr["kv"]*(tr["kp"]*(g-q)-500*(q-pp)), -10, 10)
                force = tr["gtau"]*voltage - fv*v-offset
                dv = v + force*.001/mass
                if friction:
                    # Implicit Coulomb step. No instantaneous reversal from friction alone.
                    dv = np.sign(dv)*np.maximum(0., np.abs(dv)-fc*.001/mass)
                pp, p, q, v = p, q, q+.0005*(dv+v), dv
                if (h+1) % 20 == 0:
                    out.append(q)
            err = np.stack(out, axis=1)-target
            yield dict(task="forward_200ms", sequence="pulse", access=access,
                       method="Coulomb" if friction else "no_Coulomb",
                       n=len(idx), unit="mm", score=np.mean(err**2)**.5*1000,
                       mass=mass, fv=fv, fc=fc if friction else 0, offset=offset)


def ur_files(root, ros=False):
    with Path(__file__).with_name("ur_files.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["filename"].startswith("ros-") != ros:
                continue
            p = root / "ur10" / r["folder"] / r["filename"]
            yield p, checked(p, r["sha256"])


def ur10(root):
    """UR10e V3. The separate RTDE export runs at about 10 Hz, not 50 Hz."""
    logs = {}
    plans = defaultdict(dict)
    for p, b in ur_files(root):
        group = p.parent.name
        if p.suffix == ".json":
            plans[group][p.name.split("_")[0]] = json.loads(b)
            continue
        cols = b.split(b"\n", 1)[0].decode().strip().split()
        ix = [cols.index(k) for k in ["timestamp"] + [
            f"{s}_{i}" for s in ("actual_q", "target_q", "actual_qd", "actual_current")
            for i in range(6)]]
        a = np.loadtxt(io.BytesIO(b), skiprows=1, usecols=ix)
        dt = np.diff(a[:, 0])
        require(dt.min() > 0 and np.isfinite(a).all() and abs(np.median(dt)-.1) < .001,
                "unexpected RTDE grid")
        q, u = a[:, 1:7], a[:, 7:13]
        cuts = np.arange(8, len(a)-2, 2)
        ix = cuts[:, None]+np.arange(-8, 1)
        x = np.column_stack((np.diff(q[ix], axis=1).reshape(len(ix), -1),
                             np.diff(u[ix], axis=1).reshape(len(ix), -1),
                             q[cuts], u[cuts]-q[cuts], a[cuts, 13:]))
        y = q[cuts[:, None]+np.arange(1, 3)]-q[cuts, None]
        du = u[cuts+1]-u[cuts]
        planner = p.stem.split("_")[-1]
        logs[group] = (planner, x, y, du, dt, a[cuts, 13:19])
    require(len(logs) == 9 and len(plans) == 11, "incomplete UR10e panel")
    for group, pair in sorted(plans.items()):
        a, b = pair["real"], pair["sim"]
        same = sum(a[k]["points"] == b[k]["points"] and
                   a[k]["joint_names"] == [j.removeprefix("sim_") for j in b[k]["joint_names"]]
                   for k in a.keys() & b.keys())
        yield "plan", dict(folder=group, planner=logs[group][0] if group in logs else "unmapped",
                           real=len(a), sim=len(b), shared=len(a.keys() & b.keys()),
                           equal_waypoints=same)
    # Each complete RTDE file is held out once. The paired JSON is not used for prediction.
    for group, (planner, z, target, du, dt, vel) in sorted(logs.items()):
        train = [v for k, v in logs.items() if k != group]
        x, y, u = (np.concatenate([r[j] for r in train]) for j in (1, 2, 3))
        raw = ridge(x, y.reshape(len(y), -1), z).reshape(target.shape)
        prefix = raw.copy()
        prefix[:, 1] = ridge(np.c_[x, u], y[:, 1], np.c_[z, du])
        for mode, method, pred in (("history", "hold", np.zeros_like(target)),
                                   ("history", "cv", vel[:, None]*np.array([.1, .2])[None, :, None]),
                                   ("history", "full", raw),
                                   ("recorded_goal", "prefix", prefix)):
            e = (pred-target)*1000
            yield "rtde", dict(planner=planner, train_planners=len(train), train_cuts=len(y),
                               eval_rows=len(dt)+1, cuts=len(target), dt_med_ms=np.median(dt)*1e3,
                               dt_max_ms=max(dt)*1e3, access=mode, method=method,
                               rmse_mrad=np.sqrt(np.mean(e**2)), end_mrad=np.sqrt(np.mean(e[:, 1]**2)))


def unitraj(root):
    """Only the BeT kitchen simulation component, scored in dataset steps."""
    pins = {
        "observations_seq": "3dd97af78c09290ea3cf4a2e640ab6b9e8827026fdc7f4e4974d4af6644fb49a",
        "actions_seq": "8cd82a81135de64739ff14751fb7fa5874583b84b764c7460e9a02775267d6d1",
        "existence_mask": "22de4c4ab90a7b5f7ebad4449e15f704fc38fcfddae523922938e8fc2b33579c",
    }
    q, u, m = [np.load(io.BytesIO(checked(root / (name + ".npy"), h)), allow_pickle=False)
               for name, h in pins.items()]
    require(q.shape == (409, 566, 60) and u.shape == (409, 566, 9) and m.shape == (409, 566),
            "kitchen shapes")
    require(set(np.unique(m)) == {0., 1.} and (np.diff(m, axis=0) <= 0).all(), "invalid masks")
    rows = []
    ids = set()
    for i, n in enumerate(m.sum(0).astype(int)):
        digest = sha(q[:n, i].tobytes()+u[:n, i].tobytes())
        require(digest not in ids, "duplicate kitchen episode")
        ids.add(digest)
        idx = np.arange(8, n-10, 10)
        past = idx[:, None]+np.arange(-8, 1)
        future = idx[:, None]+np.arange(1, 11)
        hist = np.diff(q[past, i, :9], axis=1)
        x = np.column_stack((hist.reshape(len(idx), -1), u[past, i].reshape(len(idx), -1)))
        ext = u[future-1, i]-u[idx, i][:, None]
        y = q[future, i, :9]-q[idx, i, :9][:, None]
        rows.append((i, n, x, ext, y))
    fit = [r for r in rows if r[0] % 5 != 0]
    val = [r for r in rows if r[0] % 5 == 0]
    def join(which):
        return [np.concatenate([r[k] for r in which]) for k in (2, 3, 4)]
    x, a, y = join(fit)
    z, b, target = join(val)
    base = ridge(x, y.reshape(len(y), -1), z).reshape(target.shape)
    pred = np.stack([ridge(np.c_[x, a[:, 1:h+1].reshape(len(x), -1)], y[:, h],
                           np.c_[z, b[:, 1:h+1].reshape(len(z), -1)]) for h in range(10)], axis=1)
    np.testing.assert_allclose(base[:, 0], pred[:, 0], atol=1e-10, rtol=0)
    for mode, method, forecast in (("history", "hold", np.zeros_like(base)),
                                   ("history", "diff", base), ("recorded_action", "prefix", pred)):
        start = 0
        for i, n, _, _, block in val:
            err = forecast[start:start+len(block)] - block
            start += len(block)
            yield dict(source="BeT_kitchen", train_episodes=len(fit), train_cuts=len(x),
                       episode=i, valid_steps=n, cuts=len(block), access=mode, method=method,
                       rmse_native=np.mean(err**2)**.5, end_native=np.mean(err[:, -1]**2)**.5)


def ros(root):
    """Alignment diagnostic, never fed into a predictor. Keep unmatched rows visible."""
    axes = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    frames = defaultdict(list)
    offsets = defaultdict(list)
    for p, b in ur_files(root, ros=True):
        sim = p.name.startswith("ros-sim")
        prefix = "sim_ur10e_" if sim else "ur10e_"
        with io.TextIOWrapper(io.BytesIO(b), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["algoritm"] != "PRMstar" or not row["tour"]:
                    continue
                key = (sim, int(float(row["tour"])))
                sec, ns = map(int, re.findall(r"\d+", row["header"]))
                clock = sec*10**9 + ns
                stamp = datetime.fromisoformat(row["@timestamp"]).replace(tzinfo=timezone.utc)
                offsets[key].append(stamp.timestamp()-clock*1e-9)
                q = [float(re.search(r"'position':\s*([-+.\deE]+)",
                                     row[prefix+a+"_joint"])[1]) for a in axes]
                frames[key].append((clock, q))
    for tour in range(1, 11):
        def unpack(sim):
            events = frames[sim, tour]
            t = np.array([e[0] for e in events], dtype=np.int64)
            q = np.array([e[1] for e in events])
            require(len(t) > 0 and np.isfinite(q).all(), "empty/nonfinite PRMstar tour")
            order = np.argsort(t, kind="stable")
            return t[order], q[order], int((np.diff(t) < 0).sum())
        t, q, unordered = unpack(False)
        s, y, unsorted = unpack(True)
        for shift in (0, -20, 20):
            # Greedy nearest neighbour within 10 ms, without replacement. No state-dependent fit.
            indices = np.searchsorted(t, s+shift*10**6)
            candidates = []
            for j, i in enumerate(indices):
                for k in (i-1, i):
                    if 0 <= k < len(t):
                        dt = abs(t[k]-s[j]-shift*10**6)
                        if dt <= 10**7:
                            candidates.append((dt, k, j))
            used_t, used_s, pairs = set(), set(), []
            for dt, k, j in sorted(candidates):
                if k not in used_t and j not in used_s:
                    used_t.add(k)
                    used_s.add(j)
                    pairs.append((dt, np.mean((q[k]-y[j])**2)))
            yield dict(tour=tour, shift_ms=shift, real=len(t), sim=len(s), real_reorder=unordered,
                       sim_reorder=unsorted, real_ties=int((np.diff(t)==0).sum()),
                       sim_ties=int((np.diff(s)==0).sum()),
                       real_string_minus_header_s=round(float(np.median(offsets[False, tour])), 4),
                       sim_string_minus_header_s=round(float(np.median(offsets[True, tour])), 4),
                       real_med_ms=np.median(np.diff(t))/1e6, sim_med_ms=np.median(np.diff(s))/1e6,
                       pairs=len(pairs), real_unmatched=len(t)-len(pairs), sim_unmatched=len(s)-len(pairs),
                       dt_med_ms=np.median([d for d, _ in pairs])/1e6 if pairs else "NA",
                       rms_mrad=np.sqrt(np.mean([v for _, v in pairs]))*1000 if pairs else "NA")
