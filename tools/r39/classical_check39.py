"""B11 checks: mechanical identities, temporal isolation and readback of tables."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from bam_compare39 import estimate, one_history, predict, unpack
from bam_shape39 import grid_balance, profile
from pace_compare39 import folds, transfer
from pace_preview39 import packets
from pace_inverse39 import estimate as fit_inverse


def identities():
    # Solve the complete torque-driven linear two-inertia equations separately.
    k, c, b, rotor, link, extra = 1200., 2., .02, .012, .001, .025
    for hz in (.75, 5, 12, 22, 65):
        s = 2j*np.pi*hz
        common = k+c*s
        matrix = np.array([[rotor*s*s+common, -common],
                           [-common, (link+extra)*s*s+common+b*s]])
        p, q = np.linalg.solve(matrix, [1., 0.])
        g = transfer("two", np.log([k, c, b, link]), s, extra)
        np.testing.assert_allclose(g, q/p, rtol=1e-11)
        gt = transfer("sensors", [1, 0, 3, .7, 3, .7], s, 0)
        np.testing.assert_allclose(gt, 1., atol=1e-12)
    masses = np.arange(5)*.01
    stats = np.array([[[1.], [1.2+(.2+.1j)*z]] for z in masses])
    a, slope, center = fit_inverse(stats, masses)
    np.testing.assert_allclose(slope, .2+.1j, rtol=1e-10)
    np.testing.assert_allclose(a-center*slope, 1.2)
    for _, _, train, test in folds():
        assert not set(train) & set(test) and len(train)+len(test) == 15
    # Synthetic integral rows with a known positive solution and a deficient design.
    x = np.array([[.3, 1, 1], [.8, -1, -2], [-.1, 1, 3], [.2, 1, 5]])
    truth = np.array([.08, .012, .003])
    theta, _ = estimate(np.c_[x, x@truth], "joint_cv")
    np.testing.assert_allclose(theta, truth, atol=1e-12)
    assert np.isnan(estimate(np.ones((7, 4)), "joint_cv")[1])
    coeff = np.array([[2., 3., 4.5]])
    loss, scale = profile(coeff)
    assert scale[0] == 1.5 and loss[0] == 0.
    print("Independent mechanics, folds, rank, nonnegative recovery: OK")


def causality(folder):
    # Future values change only labels and the privileged design.
    t = np.arange(0, 25.2, .001)
    d = dict(time=t, des_dof_pos=np.sin(t), dof_pos=t.copy(), dof_vel=np.cos(t), motor_vel=4*t)
    x, y, ticks = packets(d, 11)
    i = len(ticks)//2
    cutoff = ticks[i]*.001
    for k in ("des_dof_pos", "dof_pos", "dof_vel", "motor_vel"):
        d[k][t > cutoff+1e-10] += 10.
    xx, yy, tt = packets(d, 11)
    assert np.array_equal(tt, ticks)
    for k in x:
        unchanged = np.array_equal(x[k][i], xx[k][i])
        assert unchanged == (not k.startswith("future_"))
    assert not np.array_equal(y[i], yy[i])
    # Do the same with the real BAM split and with PWM hidden.
    data = unpack(folder)
    for key, motion in sorted(data):
        if motion != "steps":
            continue
        info, orig = data[key, motion]
        sine = data[key, "sin_sin"][1]
        j = np.flatnonzero(np.diff(orig[:, 1]))+1
        cut = orig[j[:3], 0]
        x = orig.copy()
        x[j[2]:, 1:] += 2
        x[:, 4] += 5
        for phase in (0, 19):
            def read(sig):
                return one_history(info, sig, sine, phase, cut, 3, "position",
                                   with_intervals=True)
            q1, point, pre, _, _ = read(orig)
            q2, second, other, _, _ = read(x)
            assert q1 == q2 and point == second
            for left, right in zip(pre, other):
                np.testing.assert_array_equal(left, right)
            assert np.isfinite(grid_balance(pre, info[1], np.array([.1]))).all()
            assert np.isfinite(predict(info, .1, q1)).all()
    print("Cut mutation and hidden PWM: OK")


def collect(folder):
    def rows(name, n):
        with (folder/(name+".csv")).open() as f:
            a = list(csv.DictReader(f))
        assert len(a) == n and all(None not in x and None not in x.values() for x in a)
        return a
    def take(a, col):
        v = np.array([float(r[col]) for r in a])
        assert np.isfinite(v).all()
        return v
    cfg = json.loads((folder/"pace_params.json").read_text())
    assert len(cfg) == 160 and all(x.get("success", True) for x in cfg)
    a = rows("pace_relative", 600)
    for split in ("load", "gain"):
        for hz in ("100", "25"):
            for name in dict.fromkeys(r["method"] for r in a):
                g = [r for r in a if r["method"] == name and r["split"] == split and r["hz"] == hz]
                assert len({(r["load"], r["pd"]) for r in g}) == len(g) == 15
                assert all(r["hold"] == r["load" if split=="load" else "pd"] for r in g)
                def order(col):
                    return sum((float(x[col])-float(y[col]))*
                               (float(x["v99_true"])-float(y["v99_true"])) > 0
                               for x, y in combinations(g, 2) if x["load"] == y["load"])
                v = [take(g, k).mean() for k in ("v_rel", "v_rmse", "v99_abs", "saved_v_rel")]
                print(split, hz, name, np.round(v, 6), order("v99_est"), order("saved_v99"))
    a = rows("pace_inverse", 3600)
    for split in ("load", "gain"):
        g = [r for r in a if r["split"] == split]
        for k in ("load_linear", "load_linear_low"):
            t = np.array([take([x for x in g if int(x["perm"]) == i], k).mean()
                          for i in range(120)])
            print(split, k, t[0], (t[1:] < t[0]).sum())
    a = rows("pace_causal", 3600)
    for lag in ("0", "20"):
        for name in dict.fromkeys(r["input"] for r in a):
            g = [r for r in a if r["input"]==name and r["lead_ms"]==lag]
            assert len({(r["pd"],r["phase"],r["load"]) for r in g}) == len(g) == 300
            assert all(int(x["n"])+int(x["dropped"]) == 1237 for x in g)
            def avg(k):
                return np.median(take(g,k).reshape(3,20,5),axis=1).mean()
            print(name, lag, np.round([avg(k) for k in
                  ("peak_mae","late_peak_mae","late_peak_bias","peak_under95")],5))
    stops = rows("bam_stop", 60)
    assert len({(r["mass_g"],r["arm_cm"],r["kp"]) for r in stops}) == 60
    assert np.allclose(take(stops,"implied_mass_g")-take(stops,"mass_g"),take(stops,"bias_g"))
    print("stop sensitivity", int((take(stops, "bias_g")<0).sum()),
          np.median(take(stops,"symmetric_abs_mrad")),np.median(take(stops,"normalized_abs_mrad")))
    for path, size in [("bam_identify", 1980), ("bam_shape", 1560)]:
        a = rows(path, size)
        keys = set((r["source"],r["channel"],r["intervals"],r["method"]) for r in a)
        for key in sorted(keys):
            g = [r for r in a if (r["source"],r["channel"],r["intervals"],r["method"])==key]
            assert len({(r["mass_g"],r["arm_cm"],r["gain"]) for r in g}) == len(g) == 60
            if path=="bam_identify":
                for field in ("mass_abs_g_phases","history_abs_mrad_phases","suffix_mNm_phases"):
                    assert (take(g,field) == 20).all()
            a1 = [np.median(take(g,k)) for k in
                  ("mass_abs_g","suffix_mNm","static_abs_mrad","history_abs_mrad")]
            print(key, np.round(a1, 4))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("input", type=Path)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    identities()
    causality(args.input)
    collect(args.output)
    print("B11 verified")
