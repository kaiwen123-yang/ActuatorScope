"""AS-P14I. Independently score hardware-visible projections and original arrival matching."""
import argparse
import csv
import json
from pathlib import Path

import p14_clock as c
from p14_clock import BLOCK, NAMES, WORK, SPLITS, check, hm, np, plant, views
from p13_contact_score import draws, gates_for, gates, average, ratio, divide, STRATA, tail

REPORT = WORK/"reports"
SHORT = ("original", "projected", "visible_history", "bounded_history", "bounded_seven")
MODES = ("legacy", *views.METHODS)


def table(name, rows):
    path = REPORT/f"p14_clock_{name}.csv"
    tmp = path.with_suffix(".pending")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if v is None else format(v, ".10g")
                        if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    tmp.replace(path)
    return plant.digest(path)


def load(fold):
    seed, size = SPLITS[fold]
    group = "dev" if fold == "pilot" else fold
    done = json.loads((WORK/f"{fold}.done").read_text())
    code = c.signature()
    check(done["exit"] == 0 and done["code"] == code and len(done["jobs"]) == size//BLOCK
          and done["fold"] == fold and done["seed"] == seed, "wrong development stage")
    if fold == "repeat":
        check(done["lock"] == plant.digest(c.LOCK), "the frozen comparison changed")
    parts = []
    for i, item in enumerate(done["jobs"]):
        path = WORK/group/f"block_{i*BLOCK:04}.npz"
        cfg = dict(code=code, fold=group, begin=i*BLOCK, n=BLOCK, seed=seed)
        check(item == json.loads(path.with_suffix(".done").read_text()) and item["exit"] == 0
              and item["cfg"] == cfg and not item["hardware"] and item["sha256"] == plant.digest(path),
              "block integrity")
        with np.load(path, allow_pickle=False) as source:
            parts.append({k: source[k] for k in source.files})
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    check(np.array_equal(data["pid"], np.arange(size).repeat(4)), "dropped or duplicated parent")
    return data


def subsets(s, name):
    if name == "legacy":
        return dict(original=(np.ones_like(s["legacy_exact"]), s["legacy_exact"], s["legacy_approx"]))
    get = lambda field: s[name+"_"+field]
    ready = get("outer_ready")
    exact, near = get("outer_exact"), get("outer_approx")
    visible, bounded = get("outer_support") >= 228, get("outer_lower") >= 228
    return dict(projected=(ready, exact, near), visible_history=(ready, exact & visible, near & visible),
                bounded_history=(ready, exact & bounded, near & bounded),
                bounded_seven=(get("inner_ready"), get("inner_exact"), get("inner_approx")))


def profile(s, name, task, window, masks, tol, w):
    n = w.shape[1]
    ready, strict, near = masks
    eligible = len(strict)
    for label, match, threshold in (("strict", strict, None), ("tolerance", near, tol)):
        check(not np.any(match & ~ready), "matched incomplete view")
        conflict = gates.disjoint(gates.winners(s["J"], threshold)) & match
        match_n, conflict_n = int(match.sum()), int(conflict.sum())
        support = len(set(s["pid"][match]))
        count = average(match, n)
        bootstrap = w@count
        admissible = bootstrap > 0
        prop = divide(w@average(conflict, n), bootstrap)
        lo, hi = gates.ci(prop) if support >= 2 else (None, None)
        forced = average(match*s["forced"], n)
        coverage = gates.ci(bootstrap/n)
        yield dict(receiver=name, task=task, window=window, ties=label, parents=n, attempts=eligible,
                   complete=ready.sum(), missing=(~ready).sum(), matched=match_n, matched_parents=support,
                   coverage=match_n/eligible, coverage_low=coverage[0], coverage_high=coverage[1],
                   different=conflict_n, conditional_rate=ratio(conflict_n, match_n), rate_low=lo, rate_high=hi,
                   valid_draws=admissible.sum(), forced_mrad=ratio(forced.sum(), count.sum()),
                   all_pair_forced_mrad=forced.mean(), no_match=int(match_n == 0))


def model_report(s, name, task, w):
    n = w.shape[1]
    def by_method(label):
        return average(s[name+"_"+label], n)
    baseline = by_method("G0")
    comparison = average(s["arrival_G0"], n)
    delta = baseline-comparison
    interval = gates.ci((w@delta)/n)
    return dict(receiver=name, task=task, parents=n, pairs=len(s["pid"]),
                G0_mrad=baseline.mean(), G1_mrad=by_method("G1").mean(),
                G0_vs_arrival_mrad=delta.mean(), low=interval[0], high=interval[1],
                top1_count=int(np.ceil(n*.01)), top1_mrad=tail(baseline), max_mrad=baseline.max(),
                missing_G0_mrad=s[name+"_G0"][~s[name+"_outer_ready"]].mean()
                if not s[name+"_outer_ready"].all() else None)


def public_panel(s, fold):
    out = {k: s[k] for k in ("pid", "phase", "J", "aa", "law", "forced", "half")}
    for name in NAMES:
        for query, bits in subsets(s, name).items():
            out[name+"_"+query] = np.stack(bits)
        if name == "legacy":
            continue
        out[name+"_action"] = np.stack([s[name+"_G0_choice"], s[name+"_G1_choice"]]).astype("i1")
        for key in ("received", "duplicate", "projected", "adapter_ns", "infer_ns"):
            out[name+"_"+key] = s[name+"_"+key]
    path = REPORT/f"p14_clock_{fold}_pairs.npz"
    part = path.with_suffix(".pending.npz")
    np.savez_compressed(part, **out)
    part.replace(path)
    return plant.digest(path)


def timing(s, name):
    prefix = name+"_"
    rows = s[prefix+"adapter_ns"]/1000
    calls = s[prefix+"infer_ns"]/1e6
    supported = s[prefix+"outer_ready"]
    hidden = s[prefix+"outer_lower"]
    received = s[prefix+"received"]
    return dict(receiver=name, time_base="host_replay", samples=len(rows), blocks=len(calls),
                adapter_p50_us=np.median(rows), adapter_p95_us=np.percentile(rows, 95),
                adapter_p99_us=np.percentile(rows, 99), adapter_max_us=rows.max(),
                G0_G1_batch_ms=calls.mean(), batch_histories=8*BLOCK, streams=len(received),
                valid_mean=received.mean(), reused_samples=s[prefix+"duplicate"].sum(),
                original_held_samples=s["clock_duplicates"].sum(),
                linear_interpolations=s[prefix+"projected"].sum(), complete_streams=s[prefix+"ready"].sum(),
                complete_pairs=supported.sum(), early_bound_pairs=(supported & (hidden < 228)).sum(),
                incomplete_pairs=(~supported).sum())


def score(fold):
    seed, size = SPLITS[fold]
    limits = json.loads(hm.FREEZE.read_text())["AA95_mrad"]
    s = load(fold)
    w = draws(size//4)
    profiles, comparisons, estimators = [], [], []
    for task in range(1, 5):
        ix = s["pid"] % 4 == task-1
        values = {key: val[ix] for key, val in s.items() if len(val) == len(ix)}
        tol = limits[f"free_native_{task}"]
        for name in NAMES:
            for view, masks in subsets(values, name).items():
                profiles.extend(profile(values, name, task, view, masks, tol, w))
            if name == "legacy":
                continue
            estimators.append(model_report(values, name, task, w))
            for label in STRATA:
                active = np.ones(len(values["pid"]), bool) if label == "all" else values["law"] == label
                records = {k: values[k][active] for k in ("pid", "J", "aa", "forced", "half")}
                records.update(G0=values[name+"_G0"][active], G1=values[name+"_G1"][active],
                               exact=values[name+"_outer_exact"][active],
                               approx=values[name+"_outer_approx"][active])
                for r in gates_for("free_native", task, label, records, tol, w):
                    # The gate arithmetic is informative, but each row changes
                    # the input representation or the packet transport.
                    outcome = r.pop("joint")
                    comparisons.append(dict(receiver=name, projection_only=outcome, **r))
    check(len(profiles) == 360 and len(comparisons) == 352 and len(estimators) == 44,
          "missing condition")
    summaries = dict(matches=profiles, projected=comparisons, estimators=estimators,
                     timing=[timing(s, name) for name in views.METHODS])
    hashes = {k: table(fold+"_"+k, rows) for k, rows in summaries.items()}
    hashes["pairs"] = public_panel(s, fold)
    scorer = plant.digest(Path(__file__))
    if fold == "dev":
        cfg = dict(seed=seed, parents=size, code=c.signature(), scorer=scorer,
                   dev=plant.digest(WORK/"dev.done"), output=hashes, repeat_seed=14121632,
                   repeat_n=2048, methods=list(NAMES), windows=list(SHORT), bootstrap_seed=111217,
                   bootstrap_n=10000, AA95_mrad={k: v for k, v in limits.items() if k.startswith("free_native_")},
                   hardware=False, simultaneous_intervals=False, projection_is_original=False)
        if c.LOCK.exists():
            check(json.loads(c.LOCK.read_text()) == cfg, "frozen results changed")
        else:
            c.record(c.LOCK, cfg)
    c.record(WORK/f"{fold}_score.done", dict(exit=0, scorer=scorer, outputs=hashes, hardware=False))
    print("checked", fold, size, "parents", len(profiles), "match rows", flush=True)
    for method in NAMES:
        for row in profiles:
            if row["receiver"] == method and row["window"] in ("original", "projected") and row["ties"] == "tolerance":
                print(method, row["task"], row["complete"], row["matched"], row["different"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=SPLITS)
    p.add_argument("--generate", action="store_true", help="Generate or verify the input blocks before scoring")
    args = p.parse_args()
    # Runtime measurements vary by host. Keep the execution-specific manifest
    # and results local, leaving the published evidence unchanged on replay.
    REPORT.mkdir(parents=True, exist_ok=True)
    c.LOCK = REPORT/"p14_clock_lock.json"
    if args.generate:
        c.main(args.fold)
    with c.locked(WORK/"score"):
        score(args.fold)
