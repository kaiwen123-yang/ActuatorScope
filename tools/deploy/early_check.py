"""Validate cutoff tables, optionally compare direct choices with a complete masked replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def validate():
    with (ROOT/"results/p11_control_early.csv").open(encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    assert len(entries) == 16
    for w in (1, 5, 12, 17):
        group = {r["stage"]: r for r in entries if int(r["lead"]) == w}
        assert set(group) == {"light", "fit", "fork", "selected"}
        r = group["selected"]
        assert int(r["parents"]) == 128 and int(r["histories"]) == 1024
        assert int(r["ready"]) == int(r["scored"]) == 1024-int(r["no_output"])
        assert int(group["fork"]["ready"]) == int(r["fork_used"])
        assert int(group["fit"]["ready"]) == int(r["fit_used"])+int(r["fork_used"])
        assert int(group["light"]["ready"]) == int(r["ready"])
        if int(r["no_output"]):
            assert r["full_mrad"] == r["delta_fork"] == "NA"
        if w == 1:
            assert int(group["fork"]["action_changes"]) == 0
        for row in group.values():
            times = [float(row[k]) for k in ("p50", "p95", "p99", "p999", "max")]
            assert min(times) > 0 and times == sorted(times)
    print("PASS 16 timing rows, 4 cutoffs, all queue and fallback counts.")


def masked(run, pack):
    from early import (load, load_pack, Ort, design, LEADS, H, projected, proposals, inputs,
                       refine, simulate, history)
    from p11_physics import select

    raw = load("validation")
    receipt, path, data = load_pack(pack)
    engine = Ort(path, receipt, data)
    batch = json.loads((run/"part_0000.json").read_bytes())
    checked = 0
    for record in batch:
        i = record["index"]
        order = int(design(512+i//8)[-1]) if i//8 % 4 == 3 else None
        for lead in LEADS:
            k = H-lead+1
            rx = raw["rx"][i:i+1].copy()
            rx[:, k:] = np.nan
            h = projected(rx[:, :k])
            r = raw["ref"][i]
            menu = (None, None) if order is not None else (raw["plan"][i], raw["gain"][i])
            u, g = proposals(h, *menu, r, order)
            p = select(h, "known", 4)
            pick = []
            for refit in (False, True):
                if refit:
                    p[:1] = refine(h, p[:1])
                z = history(h, p[:1])[0]
                y = simulate(z, p[:1], u[None], g[None])[0][0]
                pick.append(int(np.argmin(np.mean((y-r)**2, -1))))
            out = engine(inputs(p, h, u, g, r))
            pick.append(int(np.argmin(out["cost"])))
            saved = next(row for row in record["records"] if row["window"] == lead)
            assert pick == saved["actions"]
            checked += len(pick)
    print("PASS", checked, "masked full-history choices; no subsequent packet values.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--pack", type=Path)
    args = cli.parse_args()
    if args.run:
        masked(args.run, args.pack)
    else:
        validate()
