"""AS-P09V. Development-only motion strata on the P08D public validation files.

Run python -B tools/p09_segments.py "$NA" [--write]. Only P08D train/validation
CSVs are used. Video times are independent, never passed to this calculation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from p08_public import FILES, OUT, design, join, load_file, paths, require, ridge

MODELS = ("hold", "velocity", "diff", "ridge9_d")
DEST = OUT / "p09_segments.csv"
CLIPS = {"omx": "data/weight/pick_place_object_500g/validation/001.csv",
         "so101": "data/so101/go_up_and_stay_still/500g/validation/001.csv"}


def clock(src, arm):
    """Report timing and descriptive fields separately from the model."""
    x = np.genfromtxt(src / CLIPS[arm], delimiter=",", names=True)
    t = x["timestamp"]
    print(arm, len(t), "rows, duration and median step, s:",
          t[-1]-t[0], np.median(np.diff(t)))
    if arm == "omx":
        ids = np.flatnonzero(x["force_z"] == -4.9)
        require(np.all(np.diff(ids) == 1), "Disjoint labels")
        print("OMX constant label -4.9 (not a torque measurement), count, start, end:",
              len(ids), t[ids[0]], t[ids[-1]])
    else:
        ix = (t > 6.6) & (t <= 8.5)
        print("SO-101 6.6 < t <= 8.5, rows and max joint span, mrad:", ix.sum(),
              1e3*max(np.ptp(x[f"pos{j}"][ix]) for j in range(1, 6)))


def fit(train, test):
    """Only history features, as in P08D. No future motion or video flags."""
    x, z = join(train, labels=True), join(test)
    y = x["y"].reshape(len(x["y"]), -1)
    speed = z["speed"]
    shape = (len(speed), 10, speed.shape[1])
    out = {"hold": np.zeros(shape),
           "velocity": speed[:, None] * (np.arange(1, 11)/50)[None, :, None]}
    for flags, name in (("", "diff"), ("aed", "ridge9_d")):
        out[name] = ridge(design(x, flags), y, design(z, flags)).reshape(shape)
    return out


def spans(v):
    d = v["speed"].shape[1]
    # P08D x9 has q_t, g_t-q_t, eight position increments, eight goal increments.
    dq = v["x9"][:, 2*d:10*d].reshape(-1, 8, d)
    zero = np.zeros_like(dq[:, :1])
    return [1e3*np.ptp(np.concatenate([zero, a], axis=1), axis=1).max(1)
            for a in (dq.cumsum(axis=1), v["y"])]


def blocks(src, arm, ref):
    records = [load_file(src, f, arm) for f in paths(src, arm)]
    train = [v for v in records if v["train"]]
    val = [v for v in records if not v["train"]]
    for split in ("within", "motion"):
        scores = {}
        for motion in ("lift", "pick"):
            fit_set = [v for v in train if split == "within" or v["motion"] != motion]
            test = [v for v in val if v["motion"] == motion]
            forecast = fit(fit_set, test)
            start = 0
            for v in test:
                n = len(v["y"])
                pred = np.stack([forecast[m][start:start+n] for m in MODELS], axis=-1)
                se = np.mean((1e3*(pred-v["y"][..., None]))**2, axis=(1, 2))
                np.testing.assert_allclose(np.sqrt(se.mean(0)),
                    [ref[arm, split, motion, str(v["grams"]), m] for m in MODELS],
                    rtol=0, atol=1e-6)
                scores[v["file"]] = np.column_stack([*spans(v), se])
                start += n
            require(start == len(forecast["diff"]), "forecast count")
        require(len(scores) == len(val), "file count")
        for scope, files in [("all", sorted(scores)), ("clip", [CLIPS[arm]])]:
            for threshold in ([2.5, 5., 10.] if scope == "all" else [5.]):
                joined = np.concatenate([scores[f] for f in files])
                hist, future = joined[:, :2].T > threshold
                masks = {"all": np.ones(len(hist), bool), "LL": ~hist & ~future,
                         "LH": ~hist & future, "HL": hist & ~future, "HH": hist & future}
                require(sum(a.sum() for k, a in masks.items() if k != "all") == len(hist),
                        "partition")
                # Equivalent to selecting a prediction before scoring using only
                # the history span: preserve q_t if low, use diff otherwise.
                gated = np.where(hist, joined[:, 2+MODELS.index("diff")],
                                 joined[:, 2+MODELS.index("hold")])
                errors_by_model = np.column_stack([joined[:, 2:], gated])
                total = errors_by_model.sum(0)
                for key, mask in masks.items():
                    # Counts include only files containing this type of window.
                    contributing = sum(b.any() for b in np.split(mask, np.cumsum(
                        [len(scores[f]) for f in files])[:-1]))
                    row = dict(arm=arm, split=split, scope=scope, threshold_mrad=threshold,
                               stratum=key, files=contributing, windows=mask.sum())
                    for j, name in enumerate((*MODELS, "history_gate")):
                        errors = errors_by_model[mask, j]
                        row[name+"_mrad"] = np.sqrt(errors.mean()) if len(errors) else ""
                        row[name+"_sse_share"] = errors.sum()/total[j]
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with (OUT / "p08_public_scores.csv").open(encoding="utf-8", newline="") as f:
        ref = {(r["arm"], r["split"], r["motion"], r["grams"], r["model"]):
               float(r["rmse_mrad"]) for r in csv.DictReader(f)}
    rows = []
    for arm in FILES:
        clock(args.source, arm)
        rows.extend(blocks(args.source, arm, ref))
    require(len(rows) == 80, "output size")
    if args.write:
        with DEST.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    with DEST.open(encoding="utf-8", newline="") as f:
        for row, saved in zip(rows, csv.DictReader(f), strict=True):
            require(list(row) == list(saved), "output columns")
            for k, v in row.items():
                if isinstance(v, str):
                    require(v == saved[k], "label or missing value")
                else:
                    np.testing.assert_allclose(v, float(saved[k]), rtol=1e-8, atol=1e-8)
    print("Verified 152 P08D file-level scores and 80 AS-P09V diagnostic rows.")


if __name__ == "__main__":
    main()
