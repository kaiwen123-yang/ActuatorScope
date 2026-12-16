"""Supplementary diagnostics: evaluate the fixed gate before and after fallback."""
import argparse
from pathlib import Path

import numpy as np

from tools.risk12.core import pick, require
from .model import CONFIG
from .policy import masks, policies
from .score import PREFIX, TABLES, load, save_or_check, tail


def conditional(split, p, actual, q):
    regret = actual-actual.min(1, keepdims=True)
    wins = np.take_along_axis(regret, p["world_choice"], axis=1) <= CONFIG["common_tolerance"]
    known = masks(p, actual)
    sections = {key:known[key] for key in ("all", "G0_cost8_both_wrong", "high_G0", "unanimous8",
                                            "no_best8", "no_best21")}
    sections["no_best12"] = ~wins[:, :12].any(1)
    sections["D9_only_hit"] = sections["no_best12"] & wins[:, 12:].any(1)
    sections["high_G0_over5"] = sections["high_G0"] & (pick(regret, p["G0"]) > CONFIG["margin"])
    for name, a, proposed, accepted, upper in policies(p, q):
        if not name.startswith("full_") or accepted is None:
            continue
        before, after = pick(regret, proposed), pick(regret, a)
        high, worse = before > CONFIG["margin"], after > CONFIG["margin"]
        for label, keep in sections.items():
            denied = keep & ~accepted
            ok = keep & accepted
            helped = denied & (after < before-CONFIG["common_tolerance"])
            hurt = denied & (after > before+CONFIG["common_tolerance"])
            def avg(values, subset):
                return values[subset].mean() if subset.any() else "NA"
            yield dict(split=split, method=name, stratum=label, histories=int(keep.sum()),
                       parents=int(keep.reshape(-1, 8).any(1).sum()),
                       original_over5=int((keep & high).sum()), accepted=int(ok.sum()),
                       accepted_over5=int((ok & high).sum()), accepted_rate_over5=avg(high, ok),
                       rejected=int(denied.sum()), rejected_over5=int((denied & high).sum()),
                       rescued=int((denied & high & ~worse).sum()),
                       created=int((denied & ~high & worse).sum()), both_over5=int((denied & high & worse).sum()),
                       final_over5=int((keep & worse).sum()), improved=int(helped.sum()), hurt=int(hurt.sum()),
                       rejected_delta_mrad=avg(after-before, denied), original_mrad=avg(before, keep),
                       final_mrad=avg(after, keep))


def tail_differences(split, p, actual, q):
    """Keep the largest ceil(1%) of histories *after* resampling entire parents."""
    names = ["G0", "GN4", "cost8", "D9", "full_point", "full_point_gate_GN4", "full_upper",
             "full_upper_gate_GN4", "no_D9_point", "no_ARX_point"]
    regret = actual-actual.min(1, keepdims=True)
    values = {m:pick(regret, a) for m, a, *_ in policies(p, q) if m in names}
    k, n = int(np.ceil(len(actual)*.01)), len(actual)//8
    draw = np.random.default_rng(CONFIG["boot_seed"]).integers(0, n, (10000, n))
    boot = {}
    for name in names:
        blocks = []
        for group in np.array_split(draw, 100):
            sampled = values[name].reshape(-1, 8)[group].reshape(len(group), -1)
            sampled.partition(-k, axis=1)
            blocks.append(sampled[:, -k:].mean(1))
        boot[name] = np.concatenate(blocks)
    for name in names:
        for base in ("GN4", "cost8", "full_point", "full_upper"):
            if name == base:
                continue
            lo, hi = np.percentile(boot[name]-boot[base], [2.5, 97.5])
            yield dict(split=split, method=name, reference=base, parents=n, tail_n=k,
                       tail_mrad=tail(values[name])[1], reference_mrad=tail(values[base])[1],
                       delta_mrad=tail(values[name])[1]-tail(values[base])[1], lo=lo, hi=hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=TABLES)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    require(not args.write or args.out != TABLES, "use a new output directory")
    rows, tails = [], []
    for split, data, j, q in load(args.out):
        if split == "calibration":
            continue
        rows.extend(conditional(split, data, j, q))
        tails.extend(tail_differences(split, data, j, q))
    save_or_check(args.out / (PREFIX+"fallback.csv"), rows, args.write)
    save_or_check(args.out / (PREFIX+"tail_pairs.csv"), tails, args.write)
