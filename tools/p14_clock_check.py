"""Reconstruct clock-adapter scores, counts and timing from public pair-level evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1]/"results"
SIZES = {"pilot": 32, "dev": 512, "repeat": 2048}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(value, represented):
    if value is None:
        check(represented == "NA", "zero denominator needs NA")
    elif not np.isclose(float(value), float(represented), atol=2e-8, rtol=2e-8):
        raise ValueError(f"summary discrepancy {value} / {represented}")


def quotient(x, n):
    return x/n if n > 0 else None


def audit_intervals(rows, z, masks, conflict, lock):
    # A second implementation draws complete parents directly from the public
    # paired observations. Aggregate all method columns in a single matrix.
    n = int(masks[1].sum()//4)
    rng = np.random.default_rng(lock["bootstrap_seed"])
    ids = rng.integers(0, n, (lock["bootstrap_n"], n), dtype=np.int64)
    histogram = np.stack([np.bincount(a, minlength=n) for a in ids]).astype(float)
    for task in range(1, 5):
        chosen = [r for r in rows if int(r["task"]) == task]
        case = masks[task]
        support, events = [], []
        for r in chosen:
            selected = z[r["receiver"]+"_"+r["window"]][1 if r["ties"] == "strict" else 2]
            support.append(selected[case].reshape(n, 4).sum(1))
            events.append((selected & conflict[r["ties"]])[case].reshape(n, 4).sum(1))
        num = histogram @ np.array(events).T
        den = histogram @ np.array(support).T
        coverage = np.quantile(den/(n*4), [.025, .975], axis=0)
        for j, r in enumerate(chosen):
            valid = den[:, j] > 0
            close(valid.sum(), r["valid_draws"])
            close(coverage[0, j], r["coverage_low"])
            close(coverage[1, j], r["coverage_high"])
            bounds = np.quantile(num[valid, j]/den[valid, j], [.025, .975]) if (
                np.count_nonzero(support[j]) >= 2) else (None, None)
            close(bounds[0], r["rate_low"])
            close(bounds[1], r["rate_high"])


def load_manifest(folder):
    lock = json.loads((folder/"p14_clock_lock.json").read_text())
    check((lock["seed"], lock["parents"], lock["repeat_seed"], lock["repeat_n"]) ==
          (14121631, 512, 14121632, 2048), "fold allocation")
    check(lock["projection_is_original"] is False and not lock["hardware"], "scope")
    old = json.loads((RESULTS/"p13_contact_menu_lock.json").read_text())
    check(lock["AA95_mrad"] == old["AA95_mrad"], "changed HM tolerances")
    for key, digest in lock["output"].items():
        suffix = ".npz" if key == "pairs" else ".csv"
        raw = (folder/("p14_clock_dev_"+key+suffix)).read_bytes()
        if suffix == ".csv":
            raw = raw.replace(b"\r\n", b"\n")
        check(hashlib.sha256(raw).hexdigest() == digest, "development hash "+key)
    return lock


def audit(folder, fold, lock):
    n = SIZES[fold]
    prefix = "p14_clock_"+fold+"_"
    def read(label):
        with (folder/(prefix+label+".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with np.load(folder/(prefix+"pairs.npz"), allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    with np.load(folder/(prefix+"support.npz"), allow_pickle=False) as f:
        support = {k: f[k] for k in f.files}
    check(np.array_equal(z["pid"], np.arange(n).repeat(4)), "parent inventory")
    check(np.array_equal(z["law"], np.tile(["PD", "PID", "cascade", "PID"], n)), "drive inventory")
    J = z["J"]
    check(J.shape == (n*4, 2, 7) and np.all(np.isfinite(J)) and np.all(J >= 0), "candidate scores")
    oracle = J.min(2)
    forced = J.mean(1).min(1)-oracle.mean(1)
    np.testing.assert_allclose(z["forced"], forced, rtol=0, atol=1e-10)
    if fold == "dev":
        with np.load(folder/"p14_clock_pilot_pairs.npz", allow_pickle=False) as previous:
            for k in ("pid", "J", "aa", "half", "law"):
                np.testing.assert_array_equal(z[k][:128], previous[k])
    methods = lock["methods"]
    check(methods[0] == "legacy" and len(set(methods)) == len(methods) == 12, "receiver inventory")
    masks = {t: z["pid"] % 4 == t-1 for t in range(1, 5)}
    tolerances = {t: lock["AA95_mrad"][f"free_native_{t}"] for t in masks}
    thresholds = np.array([tolerances[k] for k in masks])[z["pid"] % 4]
    optimal = {
        "strict": np.eye(7, dtype=bool)[J.argmin(-1)],
        "tolerance": J <= oracle[..., None]+thresholds[:, None, None]}
    conflict = {k: ~(v[:, 0] & v[:, 1]).any(1) for k, v in optimal.items()}
    regrets = {}
    for name in methods[1:]:
        # The frozen pair archive's <receiver>_projected field is the interpolation
        # count. Recover the pair mask under an explicitly separated name.
        z[name+"_interpolations"] = z.pop(name+"_projected")
        z[name+"_projected"] = np.stack([support[name+"_outer_"+key] for key in ("ready", "exact", "approx")])
        action = z[name+"_action"]
        check(action.shape == (2, n*4, 2) and np.all((action >= 0) & (action < 7)), "forecast choices")
        chosen = np.take_along_axis(J[None], action[..., None], axis=3)[..., 0]
        regrets[name] = (chosen-oracle).mean(-1)
        first = z[name+"_projected"]
        visible = z[name+"_visible_history"]
        bounded = z[name+"_bounded_history"]
        check(np.all(bounded <= visible) and np.all(visible <= first), "command-history support")
        np.testing.assert_array_equal(visible[1:], first[1:] & (support[name+"_outer_support"] >= 228))
        np.testing.assert_array_equal(bounded[1:], first[1:] & (support[name+"_outer_lower"] >= 228))
        inner_ready = z[name+"_bounded_seven"][0]
        check(np.all(support[name+"_inner_lower"][inner_ready] >= 228), "protected window crossed order")
    tab = read("matches")
    seen = set()
    for r in tab:
        name, view, rule, task = r["receiver"], r["window"], r["ties"], int(r["task"])
        seen.add((name, view, rule, task))
        ready, exact, near = z[name+"_"+view]
        check(np.all(exact <= near) and np.all(near <= ready), "incomplete receiver pair")
        section = masks[task]
        use = section & (exact if rule == "strict" else near)
        count = use.sum()
        diff = (use & conflict[rule]).sum()
        close(n//4, r["parents"])
        close(n, r["attempts"])
        close(ready[section].sum(), r["complete"])
        close((~ready[section]).sum(), r["missing"])
        close(count, r["matched"])
        close(len(set(z["pid"][use])), r["matched_parents"])
        close(count/n, r["coverage"])
        close(diff, r["different"])
        close(quotient(diff, count), r["conditional_rate"])
        close(quotient(forced[use].sum(), count), r["forced_mrad"])
        close(forced[use].sum()/n, r["all_pair_forced_mrad"])
    check(len(seen) == len(tab) == 360, "match rows")
    audit_intervals(tab, z, masks, conflict, lock)
    tab = read("projected")
    seen = set()
    for r in tab:
        name, rule, law, task = r["receiver"], r["ties"], r["firmware"], int(r["task"])
        seen.add((name, rule, law, task))
        sample = masks[task] & (True if law == "all" else z["law"] == law)
        count = len(set(z["pid"][sample]))
        matches = sample & z[name+"_projected"][1 if rule == "strict" else 2]
        changes = (conflict[rule] & matches).sum()
        fraction = quotient(changes, matches.sum())
        aa = z["aa"][sample].reshape(count, -1).mean(1)
        mdd = 2.8*aa.std(ddof=1)/np.sqrt(count)
        h = (J[sample]-oracle[sample, :, None]).mean((0, 1)).min()
        best = optimal[rule][sample]
        share = (best/best.sum(2, keepdims=True)).mean((0, 1))
        g0, g1 = regrets[name][:, sample].mean(1)
        close(count, r["parents"])
        close(matches.sum(), r["matched"])
        close(changes, r["different"])
        close(fraction, r["A4_rate"])
        close(0 if rule == "strict" else tolerances[task], r["tie_mrad"])
        for k, value in enumerate(share):
            close(value, r["opt_"+str(k)])
        close(h, r["H_mrad"])
        close(mdd, r["MDD_mrad"])
        close(g0, r["G0_mrad"])
        close(g1, r["G1_mrad"])
        close(g1-g0-.2*h, r["A3_margin_mrad"])
        passed = share.max() <= .5 and h >= 10*mdd > 0 and g1-g0 >= .2*h and fraction is not None and fraction >= .10
        check(bool(passed) == (r["projection_only"] == "pass"), "projection classification")
    check(len(seen) == len(tab) == 352, "projection rows")
    tab = read("estimators")
    for r in tab:
        name, task = r["receiver"], int(r["task"])
        mask = masks[task]
        means = regrets[name][0, mask].reshape(-1, 4).mean(1)
        diff = means-regrets["arrival"][0, mask].reshape(-1, 4).mean(1)
        close(means.mean(), r["G0_mrad"])
        close(regrets[name][1, mask].mean(), r["G1_mrad"])
        close(diff.mean(), r["G0_vs_arrival_mrad"])
        close(np.sort(means)[-int(np.ceil(len(means)*.01)):].mean(), r["top1_mrad"])
        close(means.max(), r["max_mrad"])
    check(len(tab) == 44, "estimator rows")
    tab = read("timing")
    for r in tab:
        name = r["receiver"]
        t = z[name+"_adapter_ns"]/1e3
        check(len(t) == n and np.all(t > 0), "per-parent timing")
        for q in (50, 95, 99):
            close(np.percentile(t, q), r[f"adapter_p{q}_us"])
        close(t.max(), r["adapter_max_us"])
        close(z[name+"_infer_ns"].mean()/1e6, r["G0_G1_batch_ms"])
        close(z[name+"_duplicate"].sum(), r["reused_samples"])
        close(z[name+"_received"].mean(), r["valid_mean"])
        close(z[name+"_projected"][0].sum(), r["complete_pairs"])
        close(support[name+"_ready"].sum(), r["complete_streams"])
        close(support["legacy_held"].sum(), r["original_held_samples"])
        close(z[name+"_interpolations"].sum(), r["linear_interpolations"])
        close((z[name+"_projected"][0] & (support[name+"_outer_lower"] < 228)).sum(), r["early_bound_pairs"])
        if name.startswith("thin"):
            check(int(r["reused_samples"]) == 0, "duplicate evidence after thinning")
    check(len(tab) == 11, "timing rows")
    print(f"PASS {fold}: {n} parents, {n*4} paired attempts, 360 support + 352 projection + 44 score + 11 timing rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=RESULTS)
    p.add_argument("--dev-only", action="store_true")
    args = p.parse_args()
    cfg = load_manifest(args.reports)
    for stage in ("pilot", "dev") if args.dev_only else SIZES:
        audit(args.reports, stage, cfg)
