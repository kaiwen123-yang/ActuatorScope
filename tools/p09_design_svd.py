"""Verify P08 nominal perturbation geometry only. No hardware and no v1 data.

Read CSVs from the ActuatorScope checkout. E.g. python -B tools/p09_design_svd.py --repo .
The optional --output path saves the same CSV written to standard output.
"""
import argparse
import csv
import io
from pathlib import Path

import numpy as np


def designs():
    pulse = np.zeros(12)
    pulse[:3] = [.5, 1, .5]

    def signed(shifts):
        return np.array([np.roll(pulse, s) * d for s in shifts for d in (1, -1)])

    amplitudes = [1, -1, 3, -3, 5, -5]
    result = {name: signed([0, 6]) for name in ("source", "challenge", "combinations")}
    result.update({name: np.outer(amplitudes, pulse) for name in ("hidden", "repeat")})
    for i in range(3):
        result[f"proposed_rank1_{i}"] = np.outer(amplitudes, np.roll(pulse, 3*i))
    for i in range(3):
        magnitudes = np.repeat(np.roll([1, 3, 5], i), 2)[:, None]
        result[f"proposed_rank3_{i}"] = signed([0, 3, 6]) * magnitudes
    bank = lambda rank: sorted(tuple(r) for k, a in result.items()
                               if k.startswith(f"proposed_rank{rank}") for r in a)
    if bank(1) != bank(3):
        raise ValueError("unbalanced normalized command set")
    return result


def verify(repo):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["menu", "parents", "diff_candidates", "rank", "stable_rank",
                     "norm_s1", "norm_s2", "norm_s3", "total_norm_energy", "max_amplitude"])
    t = np.arange(200)//17
    for name, a in designs().items():
        amps = {1: 1.}
        if not name.startswith("proposed"):
            with (repo/"results"/f"p08_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
                amps = {r["parent_id"]: float(r["pulse_rad"]) for r in csv.DictReader(f)}
            if len(amps) != 64 or min(amps.values()) <= 0:
                raise ValueError(f"wrong count or amplitude for {name}")
        d = a[:, t]
        s = np.linalg.svd(d, compute_uv=False)
        rank = np.linalg.matrix_rank(d)
        if not all(np.linalg.matrix_rank(amp*d) == rank for amp in amps.values()):
            raise ValueError(f"rank mismatch for {name}")
        writer.writerow([name, len(amps) if len(amps) > 1 else None, len(a), rank,
                         round(float((s@s)/(s[0]**2)), 8), *np.around(s[:3], 8),
                         np.round(np.sum(d*d), 6), np.round(np.abs(d).max(), 6)])
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = verify(args.repo)
    if args.output:
        args.output.write_bytes(summary.encode("utf-8"))
    print(summary, end="")
