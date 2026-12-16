"""Recover receiver-support masks omitted by a duplicate key in the frozen NPZ export.

Read-only with respect to both the simulation blocks and the frozen scores.
"""
import argparse
import numpy as np

from p14_clock_score import REPORT, c, load, views


def export(fold):
    c.LOCK = REPORT/"p14_clock_lock.json"
    data = load(fold)
    payload = {"legacy_held": data["clock_duplicates"].astype("u1")}
    for name in views.METHODS:
        for suffix in ("outer_ready", "outer_exact", "outer_approx", "outer_support", "outer_lower",
                       "inner_support", "inner_lower", "ready"):
            field = name+"_"+suffix
            value = data[field]
            payload[field] = value if value.dtype == bool else value.astype("<i2")
            np.testing.assert_array_equal(value, payload[field])
    output = REPORT/f"p14_clock_{fold}_support.npz"
    temp = output.with_suffix(".pending.npz")
    np.savez_compressed(temp, **payload)
    temp.replace(output)
    print(fold, len(data["pid"]), "paired support rows", c.plant.digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev-only", action="store_true")
    args = p.parse_args()
    for phase in ("pilot", "dev") if args.dev_only else c.SPLITS:
        export(phase)
