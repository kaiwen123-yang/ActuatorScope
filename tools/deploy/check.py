"""Recompute paired results and check denominators in published L5 diagnostics."""
import csv
from pathlib import Path

import numpy as np

from study import validate
from replay import self_test

OUT = Path(__file__).resolve().parents[2] / "results"


def read(tag):
    with (OUT / f"p11_control_{tag}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def timing(r):
    a = [float(r[k]) for k in ("p50", "p95", "p99", "p999", "max")]
    assert np.isfinite(a).all() and a[0] > 0 and a == sorted(a)


def totals():
    host = read("host")
    assert len(host) == 39
    for key in {r["policy"] for r in host}:
        group = {r["phase"]: r for r in host if r["policy"] == key}
        assert set(group) == {"all", "first", "later"}
        for r in group.values():
            timing(r)
            assert 0 <= int(r["late"]) <= int(r["rejected"]) <= int(r["records"])
        for k in ("records", "solves", "late", "rejected", "planned_basic", "over_1ms", "over_17ms"):
            assert int(group["all"][k]) == int(group["first"][k])+int(group["later"][k])
        assert int(group["all"]["records"]) == 101376 and int(group["first"]["records"]) == 4224
    for tag in ("export", "fork500", "fork2500"):
        rows = read(tag)
        assert len(rows) == (3 if tag == "export" else 2)
        for r in rows:
            timing(r)
            assert int(r["cases"]) == (128 if tag == "export" else 1024)
            if "fp16" not in r["backend"]:
                assert float(r["qmax_mrad"]) < .005
    replay = read("replay")
    assert sum(int(r["slots"]) for r in replay[1:]) == int(replay[0]["slots"]) == 3072
    assert sum(int(r["late"]) for r in replay[1:]) == int(replay[0]["late"])
    family = read("family")
    stream = read("stream")
    assert len(family) == 60 and len(stream) == 12
    for r in family:
        timing(r)
        assert int(r["histories"]) == int(r["parents"])*8
        if r["task"] == "0":
            parts = [a for a in family if a["path"] == r["path"]
                     and a["hypotheses"] == r["hypotheses"] and a["task"] != "0"]
            assert len(parts) == 4
            for tag in ("tracking_mrad", "regret7_mrad", "delta_full"):
                np.testing.assert_allclose(float(r[tag]), np.mean([float(a[tag]) for a in parts]),
                                           rtol=1e-8, atol=1e-8)
    for r in stream:
        timing(r)
        assert int(r["histories"]) == 8*int(r["parents"]) == 1024
        assert int(r["packet_count"]) == 240*1024
        ref = next(a for a in family if a["task"] == "0" and a["hypotheses"] == r["modes"]
                   and a["path"] == "full"+r["plans"])
        np.testing.assert_allclose(float(r["tracking_mrad"])-float(r["delta_refit"]),
                                   float(ref["tracking_mrad"]), rtol=1.e-8)
    print("PASS L1 and controller denominators, timing quantiles, export summaries, refit parity.")


if __name__ == "__main__":
    self_test()
    validate(OUT)
    totals()
