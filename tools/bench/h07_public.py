"""Offline, descriptive evidence for the single-motor plan. No device, network or training."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import hashlib

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT/"data/raw/public/DaRUS-5015/v1/identification_theta_dot=1p5708.csv"
SHA = "d8627372598e7002f15703e1befe1f08f53cc1a697d25e2ea3899fadbff6eb7a"


def sources():
    with (ROOT/"results/p11_public_inputs.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    for key in ("pace", "kr300", "franka", "ur5"):
        panel = [r for r in records if r["dataset"] == key]
        print(key, len(panel), Counter(r["group"] for r in panel))
    with (ROOT/"results/p11_public_summary.csv").open(encoding="utf8") as f:
        scores = [r for r in csv.DictReader(f) if (r["dataset"], r["split"], r["access"]) ==
                  ("pace", "load", "history")]
    for method in ("gru", "transformer"):
        chosen = [r for r in scores if r["method"] == method]
        if len(chosen) != 3 or {r["seed"] for r in chosen} != {"5101", "5102", "5103"}:
            raise ValueError("unexpected P11 seed panel")
        print("PACE high_mass", method, "three-seed mean", np.mean([float(r["rmse"]) for r in chosen]), "mrad")


def temperatures(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the original DaRUS-5015 identification CSV (file 381731).")
    with path.open(encoding="utf8") as src:
        if src.readline().strip() != "t,T_L,T_H,T_E,theta_dot,tau_f":
            raise ValueError("Unexpected headers")
        x = np.loadtxt(src, delimiter=",")
    if x.shape != (443670, 6) or not np.isfinite(x).all() or not np.allclose(np.diff(x[:,0]), .0025):
        raise ValueError("Unexpected record shape or timing")
    print("Identification trace", len(x), "rows, duration s", x[-1,0]-x[0,0])
    print("start_s,end_s,n,median_lubricant_C,median_housing_C,median_ambient_C,median_speed_rad_s,median_tau_f_Nm")
    for start in (60, 520, 1030):
        block = x[(x[:,0] >= start) & (x[:,0] < start+60)]
        if len(block) != 24000:
            raise ValueError("Incomplete interval")
        print(start, start+60, len(block), *[f"{v:.6f}" for v in np.median(block[:,1:],axis=0)], sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ORIGINAL)
    p.add_argument("--panels-only", action="store_true")
    args = p.parse_args()
    sources()
    if not args.panels_only:
        temperatures(args.source)
