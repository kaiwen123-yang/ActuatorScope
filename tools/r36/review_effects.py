"""Post-hoc contrasts of existing E26 simulations. No simulation or training."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "experiments/r36"
MODELS = ("nominal", "irls", "gn3", "plain", "random", "B")
SEEDS = (3601, 3602, 3603)
PAIRS = np.triu_indices(54, 1)
DRAW = np.random.default_rng(368098).integers(0, 96, (10000, 96))


def source(tag):
    row = json.loads((HERE / f"e26{tag}.json").read_text())
    assert row["scope"] == "development_only" and not row["sealed"] and not row["hardware"]
    return row


def columns(model):
    if model in ("plain", "random", "B"):
        return [f"{model}_{s}" for s in SEEDS]
    return [model]


def paired(v):
    """One value per independent simulated system. Percentiles are descriptive."""
    assert v.shape == (96,) and np.isfinite(v).all()
    ci = np.quantile(v[DRAW].mean(1), [.025, .975])
    return np.round([v.mean(), *ci], 8).tolist()


def estimates(table, suffix):
    def gain(m):
        return table["team_" + m + suffix]["effective_N"] - table["line_" + m + suffix]["effective_N"]
    return {m: round(gain(m), 8) for m in MODELS}


def public():
    d, i, j = [source(tag) for tag in "dij"]
    assert d["roots"] == {"clean": 368004, "burst": 368005}
    assert d["seed_ids"] == list(SEEDS) and i["parents"] == j["parents"] == 96
    assert i["hold_s"] == j["hold_s"] == 10 and j["seed"] == 368008
    out = {"team_minus_line_N": {
        "I": estimates(i["table"], ""),
        "J_base": estimates(j["table"], "_base"),
        "J_reserve": estimates(j["table"], "_reserve"),
    }}
    flips = {}
    for m in MODELS[:-1]:
        rec = j["pairs"]["reserve_over_team_" + m]
        flips[m] = [round(v, 8) for v in
                    (rec["mean"], rec["passed_only"], rec["mean"] - rec["passed_only"])]
    out["J_B_minus_ref_total_both_flip_N"] = flips
    return out


def effects(data, feasible):
    # Keep all menu slots, including fallback duplicates, as in E26C/D.
    from tether26 import TEAM
    assert TEAM.tolist() == [0, 2, 5, 6, 7, 8]
    a, b = PAIRS
    assert len(a) == 1431 and (a % 9 == b % 9).sum() == 135
    errors, sizes = [], []
    for row in data:
        def grid(key):
            x = row[key][TEAM].reshape(54, 17)
            assert np.isfinite(x).all()
            return x
        y = grid("actual")
        valid = feasible(y)
        masks = (np.ones(len(a), bool), a % 9 == b % 9, valid[a] & valid[b])
        sizes.append([int(k.sum()) for k in masks])
        assert min(sizes[-1]) > 0

        def mae(key):
            residual = grid(key)[:, 0] - y[:, 0]
            delta = np.abs(residual[a] - residual[b])
            return [delta[k].mean() for k in masks]

        errors.append([np.mean([mae(k) for k in columns(m)], axis=0) for m in MODELS])
    x = np.asarray(errors)
    assert x.shape == (96, len(MODELS), 3)
    out = {"pairs_count": np.sum(sizes, axis=0).tolist(),
           "duplicate_pose_parents": sum(len(np.unique(v["poses"][TEAM], axis=0)) < 6 for v in data)}
    for col, name in enumerate(("all", "same_reference_level", "both_pass_teacher")):
        out[name] = {m: {"mae_N": round(float(x[:, r, col].mean()), 8),
                         "error_minus_B_N": paired(x[:, r, col] - x[:, -1, col])}
                     for r, m in enumerate(MODELS)}
    return out


def dual_results(folder, h, j, feasible, sha):
    # Compare all three menus in I and each of the two J variants.
    ans = {}
    for tag, suffix, index in (("i", "", None), ("j", "_base", 0), ("j", "_reserve", 1)):
        table = source(tag)["table"]
        data = {f"{a}_{m}": [] for a in ("fixed", "line", "team") for m in MODELS}
        if index is None:
            expected = h.signature()
        else:
            expected = np.array([*j.sig(), sha(j.ROOT / "input.npz")])
        for p in range(96):
            path = folder / (f"dual10/{p}.npz" if index is None else f"reserve/{p:03d}.npz")
            with np.load(path) as f:
                sig = f["sig"]
                if index is None:
                    assert sig[-1] == sha(folder / f"dual/{p:03d}.npz")
                    sig = sig[:-1]
                np.testing.assert_array_equal(sig, expected)
                for model in MODELS:
                    if index is not None:
                        raw = [f[k] for k in columns(model)]
                    for t, menu in enumerate(("fixed", "line", "team")):
                        key = menu + "_" + model
                        if index is None:
                            y = f[key]
                        else:
                            y = np.stack([z[t, index] for z in raw])
                        assert y.shape[1:] == (2, 16) and np.isfinite(y).all()
                        data[key].append(np.where(feasible(y).all(-1), y[:, 0, 0], 0.))
        for key, values in data.items():
            s = data[key] = np.stack(values, axis=1)
            ref = table[key + suffix]
            np.testing.assert_allclose([s.mean(), (s > 0).mean()],
                                       [ref["effective_N"], ref["success"]], rtol=0, atol=1e-8)
        if suffix != "_reserve":
            continue
        x = data["team_B"]
        for m in MODELS[:-1]:
            y = data["team_" + m]
            v = (x - y).mean(0)
            ref = source("j")["pairs"]["reserve_over_team_" + m]
            np.testing.assert_allclose(paired(v), [ref["mean"], *ref["ci"]], atol=1e-8)
            np.testing.assert_allclose(np.where((x > 0) & (y > 0), x - y, 0.).mean(),
                                       ref["passed_only"], atol=1e-8)
            extra = v - (data["line_B"] - data["line_" + m]).mean(0)
            ans[m] = {"interaction_N": paired(extra),
                      "different_status_parents": int(((x > 0) != (y > 0)).any(0).sum())}
    return ans


def controlled():
    # Import the frozen E26 readers only when the protected simulation shards are available.
    import common
    import hold26
    import reserve26
    import score26
    import tether26
    common.verify()
    for tag in "dij":
        name = f"e26{tag}.json"
        assert common.sha(HERE / name) == common.sha(common.OUT / name)
    base = Path(os.environ["RUN"]) / "er/learn26"
    return {
        "D": {v: effects(score26.read_all(v), tether26.feasible) for v in ("clean", "burst")},
        "J": dual_results(base, hold26, reserve26, tether26.feasible, common.sha),
    }


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--receipts"], ["--emit"]):
        raise SystemExit("use no flag for the public tables, --receipts to verify D57, --emit to print")
    output = {"scope": "development_posthoc", "public": public()}
    if sys.argv[1:]:
        output.update(controlled())
    if "--emit" in sys.argv:
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        saved = json.loads((HERE / "review_effects.json").read_text())
        assert all(saved[key] == value for key, value in output.items())
        print("Verified sections", list(output))
