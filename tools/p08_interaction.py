"""AS-P08I: post-hoc A/B history, action contrast and shared-choice diagnostics.

Only the four already scored simulations are used. The default rechecks the
released CSVs against local MATs. --public needs only NumPy and tracked files.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SUMMARY = OUT / "p08_interaction.csv"
PAIRS = OUT / "p08_interaction_pairs.csv"
# Independent parents, histories per parent, manifest tag, old score table.
PANELS = {
    "P04_nine": (48, 48, "factorial", "joint_score"),
    "P05_nine": (48, 16, "mismatch", "mm_score"),
    "P06_nine": (48, 32, "orth", "orth_score"),
    "P06_P": (48, 32, "orth", "fb_score"),
    "P07_PI": (64, 16, "p07", "p07_score"),
    "P07_PD": (64, 16, "p07", "p07_score"),
}
TOL = 1e-7  # mrad, tie handling only
FIELDS = ("base_ab", "mean_ab", "action", "interaction", "shared_excess", "base_excess")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(path, rows, write):
    if write:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    prior = read(path)
    check(len(prior) == len(rows), f"{path.name} length")
    for i, (saved, row) in enumerate(zip(prior, rows), 1):
        check(saved.keys() == row.keys(), f"{path.name} columns")
        for key, val in row.items():
            if isinstance(val, (float, np.floating)):
                ok = abs(float(saved[key])-val) < 1e-9
            else:
                ok = saved[key] == str(val)
            check(ok, f"{path.name} row {i} column {key}")


def manifest(tag):
    fold = "factorial" if tag == "factorial" else "confirm"
    return [r for r in read(OUT / f"{tag}_manifest.csv") if r["split"] == fold]


def layout(rows, panel):
    n, per, *_ = PANELS[panel]
    check(len(rows) == n*per and len({r["pair_id"] for r in rows}) == n*per//2, panel)
    counts = Counter(r["parent_id"] for r in rows)
    check(len(counts) == n and set(counts.values()) == {per}, panel+" parents")
    check(all(int(r["local_column"]) == i+1 for i, r in enumerate(rows)), panel+" order")
    for a, b in zip(rows[::2], rows[1::2]):
        check(a["member"] == "A" and b["member"] == "B", panel+" A/B")
        for k in ("parent_id", "pair_id", "source", "condition", "moving", "seed", "obs_seed",
                  "ratio", "friction_scale", "hz", "strong", "order_only"):
            check(a.get(k) == b.get(k), panel+" inconsistent "+k)


def verified(x, rows, field, shape):
    check(x.shape == (len(rows), *shape) and x.dtype == np.float32 and
          np.isfinite(x).all(), field+" shape or data")
    for a, row in zip(x, rows):
        digest = sha256(a.astype("<f4", copy=False).tobytes(order="F")).hexdigest()
        check(digest == row[field+"_sha256"], row["trace_id"]+" "+field)
    return x


def sources():
    from scipy.io import loadmat

    for tag, panel in (("factorial", "P04_nine"), ("mismatch", "P05_nine"),
                       ("orth", "P06_nine"), ("p07", "P07_PI")):
        rows = manifest(tag)
        layout(rows, panel)
        base = ROOT / "local" / tag
        prefix = "" if tag == "factorial" else "confirm_"
        key = "ref" if tag == "p07" else "plan"
        raw = loadmat(base / (prefix+"inputs.mat"), variable_names=["past", "stress", key])
        past, stress = [verified(raw[k].transpose(2, 0, 1), rows, k, (200, 8))
                        for k in ("past", "stress")]
        check(np.array_equal(past[:, :, 0], stress[:, :, 0]), panel+" history commands")
        q = loadmat(base / (prefix+"labels.mat"), variable_names=["q"])["q"].swapaxes(0, 1)
        if tag == "p07":
            ref = verified(raw["ref"].T, rows, "reference", (200,))
            verified(q, rows, "q", (200, 2, 5))
            check(np.array_equal(q[:, :, 0, 0], q[:, :, 1, 0]), "PI vs PD zero gain")
            for j, ctrl in enumerate(("P07_PI", "P07_PD")):
                yield ctrl, rows, past, stress, ref, q[:, :, j].transpose(0, 2, 1), 0
            continue
        plan = verified(raw["plan"].swapaxes(0, 1), rows, "plan", (200, 9))
        check(np.array_equal(plan[::2], plan[1::2]), panel+" A/B menu")
        ref = plan[:, :, 0]
        verified(q, rows, "q", (200, 9))
        yield panel, rows, past, stress, ref, q.transpose(0, 2, 1), 0
        if tag == "orth":
            fb = manifest("feedback")
            for r, s in zip(rows, fb):
                check(s["trace_id"] == r["trace_id"], "P06 feedback trace mismatch")
            verified(ref, fb, "reference", (200,))
            y = loadmat(base / "feedback_confirm.mat", variable_names=["q"])["q"].swapaxes(0, 1)
            verified(y, fb, "q", (200, 5))
            check(np.array_equal(y[:, :, 1], q[:, :, 0]), "P06 zero gain vs original plan")
            # P06's first gain is -0.25. Its SECOND gain is zero.
            yield "P06_P", rows, past, stress, ref, y.transpose(0, 2, 1), 1


def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def measurements(q, ref, base):
    """Rows alternate A/B. Make action effects within each history before pairing."""
    check(np.array_equal(ref[::2], ref[1::2]), "different tracking references")
    check(np.all(q[:, :, 0] == q[:, :1, 0]), "first pending command")
    q = q.astype(float) * 1000.
    ref = ref.astype(float) * 1000.
    act = q[:, np.arange(q.shape[1]) != base] - q[:, base:base+1]
    interaction = rms(act[::2] - act[1::2]).mean(1)
    ab = rms(q[::2] - q[1::2])
    cost = rms(q-ref[:, None]).reshape(-1, 2, q.shape[1])
    regret = cost - cost.min(2, keepdims=True)
    conflict = ~np.any(np.all(regret <= TOL, axis=1), axis=1)
    shared = regret.mean(1).min(1)
    excess = regret[:, :, base].mean(1)
    check(np.all((shared >= 0) & (shared <= excess)), "shared-choice inequalities")
    return dict(base_ab=ab[:, base], mean_ab=ab.mean(1),
                action=rms(act).reshape(len(ab), 2, -1).mean((1, 2)),
                interaction=interaction, shared_excess=shared, base_excess=excess,
                conflict=conflict.astype(int))


def matched_suffix(x):
    # Counts exact trailing receive slots. A value can contain older source data.
    equal = (x[::2, -120:] == x[1::2, -120:]).all(-1)
    return np.logical_and.accumulate(equal[:, ::-1], axis=1).sum(1)


def derive():
    pairs = []
    for panel, rows, past, stress, ref, q, base in sources():
        v = measurements(q, ref, base)
        v["command_slots"] = matched_suffix(past[:, :, :1])
        for view, x in (("nominal", past), ("stress", stress)):
            v[view+"_angle_slots"] = matched_suffix(x[:, :, 1:2])
            v[view+"_basic_slots"] = matched_suffix(x[:, :, :5])
            v[view+"_six_slots"] = matched_suffix(x[:, :, :6])
        for i, r in enumerate(rows[::2]):
            pairs.append(dict(panel=panel, parent_id=r["parent_id"], pair_id=r["pair_id"],
                              **{k: a[i].item() for k, a in v.items()}))
    return pairs


def summarize(pairs):
    out = []
    check(len(pairs) == 4096, "pair table size")
    for panel, (n, per, tag, score) in PANELS.items():
        meta = manifest(tag)
        layout(meta, panel)
        block = [r for r in pairs if r["panel"] == panel]
        check([(r["parent_id"], r["pair_id"]) for r in block] ==
              [(r["parent_id"], r["pair_id"]) for r in meta[::2]], panel+" IDs")
        parents = np.array([r["parent_id"] for r in block])
        novel = np.array([r.get("source", "").startswith("unseen") or r.get("source") == "combo"
                          for r in meta[::2]])
        values = {k: np.array([float(r[k]) for r in block]) for k in (*FIELDS, "conflict")}
        check(all(np.all(np.isfinite(a) & (a >= 0)) for a in values.values()), "nonfinite metric")
        conflicts = values["conflict"] == 1
        check(np.array_equal(conflicts, values["conflict"]), "conflict flag")
        slots = {k: np.array([int(r[k]) for r in block]) for k in block[0] if k.endswith("_slots")}
        check(all(np.all((a >= 0) & (a <= 120)) for a in slots.values()), "slot range")
        groups = {"all": np.ones(len(block), bool)}
        if tag != "factorial":
            groups.update(seen=~novel, novel=novel)
        prior = read(OUT / f"{score}.csv")
        for name, group in groups.items():
            size = int(group.sum())
            check(size == n*per//(2 if name == "all" else 4), panel+" group size")
            # Recover the baseline-vs-oracle gap from an existing score table.
            row = next(r for r in prior if r.get("subset", r.get("group", "all")) == name
                       and r.get("controller", "") == (panel[4:] if tag == "p07" else ""))
            gap = (float(row["original_regret"]) if panel.endswith("_nine") else
                   float(row["zero_gain" if tag == "p07" else "zero"]) - float(row["oracle"]))
            check(abs(gap-values["base_excess"][group].mean()) < 1e-8, panel+" base excess")
            filters = [("all", 0, group)]
            for key, counts in slots.items():
                windows = (1, 10, 17, 120) if key.endswith("_six_slots") else (1,)
                filters.extend((key[:-6], t, group & (counts >= t)) for t in windows)
            for view, t, keep in filters:
                count = int(keep.sum())
                bad = keep & conflicts
                out.append(dict(panel=panel, group=name, match=view, slots=t,
                                total_parents=n, total_pairs=size, parents=len(set(parents[keep])),
                                pairs=count, conflict_parents=len(set(parents[bad])),
                                conflicts=int(bad.sum()),
                                **{k: values[k][keep].mean() if count else "" for k in FIELDS},
                                shared_excess_all=values["shared_excess"][keep].sum()/size))
    return out


def self_test():
    # A common shift cancels from action effects but can change the optimum.
    q = np.array([[[0., 2.], [0., 0.]], [[0., 0.], [0., -2.]]]) / 1000.
    v = measurements(q, np.zeros((2, 2)), 1)
    check(v["interaction"][0] == 0 and v["conflict"][0] == 1, "common shift")
    np.testing.assert_allclose(v["shared_excess"], [np.sqrt(.5)])
    q[0] = 0.  # tie on A, first candidate optimal on B
    v = measurements(q, np.zeros((2, 2)), 1)
    check(v["shared_excess"][0] == 0 and v["conflict"][0] == 0, "joint optimum")
    np.testing.assert_allclose(v["interaction"], [np.sqrt(2.)])
    a = np.zeros((4, 130, 6))
    a[1, -11, 4] = 1
    check(matched_suffix(a).tolist() == [10, 120], "receive slots")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public", action="store_true", help="verify summaries from published rows")
    mode.add_argument("--write", action="store_true", help="regenerate both P08I tables from MATs")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("PASS synthetic action, ties, common shift and suffix checks")
        return
    pairs = read(PAIRS) if args.public else derive()
    rows = summarize(pairs)
    if not args.public:
        compare(PAIRS, pairs, args.write)
    compare(SUMMARY, rows, args.write)
    print("PASS", "public" if args.public else "MAT + public", len(pairs), "pair-panel rows,",
          len(rows), "summary rows")


if __name__ == "__main__":
    main()
