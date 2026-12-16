"""Publish only simulated development cost statistics. Replay policies without weights."""
import argparse
import json
from pathlib import Path

import numpy as np

from .core import (PROPOSALS, Q_ROOT, calibrate, digest, json_read, require, write)
from .lock import locked
from .score import PREFIX, TABLES, read, score_one, verify, visible


SPLITS = ("calibration", "validation", "Q")
STATS = PREFIX+"decisions.npz"
RECEIPT = PREFIX+"receipt.json"


def export(source, work, out):
    obj = locked(work)
    data = {}
    for name in SPLITS:
        d, target = visible(work, source, name)
        data[name+"_cost"] = target
        data[name+"_G0"] = d["fb"].astype("u1")
        data[name+"_V"] = d["V"]
        for p in PROPOSALS:
            data[name+"_"+p] = d[p]
    for v in data.values():
        require(v.dtype.kind in "fu" and np.isfinite(v).all(), "only finite numeric arrays")
    np.savez_compressed(out/STATS, **data)
    report = dict(policy=obj, policy_sha=digest(work/"policy.lock"),
                  protocol=json_read(work/"protocol.json"), fit=json_read(work/"fit.done"),
                  Q=json_read(work/"Q.lock"), Q_sha=digest(work/"Q.done"),
                  Q_blocks=json_read(work/"Q.done")["blocks"],
                  old_predictions=json_read(work/"proposals.done"),
                  summary_sha256=digest(out/STATS), score_sha=digest(Path(__file__).with_name("score.py")))
    write(out/RECEIPT, report)


def compare(table, actual):
    expected = read(table)
    for i, (r, s) in enumerate(zip(actual, expected, strict=True)):
        require(r.keys() == s.keys(), "result columns")
        for key, value in r.items():
            if isinstance(value, (float, np.floating)):
                ok = np.isclose(float(s[key]), value, rtol=1.e-9, atol=1.e-10)
            else:
                ok = s[key] == str(value)
            require(ok, f"{table.name} row {i+1} {key}")


def verify_hash(obj, claimed):
    import hashlib
    payload = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    require(hashlib.sha256(payload).hexdigest() == claimed, "lock hash")


def replay(out):
    verify(out)
    receipt = json_read(out/RECEIPT)
    require(receipt["summary_sha256"] == digest(out/STATS), "decision statistics digest")
    policy = receipt["policy"]
    verify_hash(policy, receipt["policy_sha"])
    verify_hash(receipt["protocol"], policy["protocol"])
    verify_hash(receipt["fit"], policy["fit"])
    verify_hash(receipt["old_predictions"], policy["proposals"])
    require(receipt["Q"]["policy"] == receipt["policy_sha"] and
            receipt["Q"]["root"] == Q_ROOT, "Q policy")
    blocks = receipt["Q_blocks"]
    require(len(blocks) == 32, "missing Q blocks")
    for j, block in enumerate(blocks):
        verify_hash(receipt["Q"], block["protocol"])
        require(block["exit"] == 0 and block["Q"] == list(range(j*8, j*8+8)), "Q block order")
    verify_hash(dict(protocol=blocks[0]["protocol"], blocks=blocks, exit=0), receipt["Q_sha"])
    expected_rows, parents, events = [], [], []
    with np.load(out/STATS, allow_pickle=False) as arrays:
        require(len(arrays.files) == 30, "unexpected statistics")
        for name in SPLITS:
            cost, fb, info = [arrays[name+"_"+k] for k in ("cost", "G0", "V")]
            n = 2048 if name == "Q" else 1024
            require(cost.shape == (n, 7) and (cost >= 0).all() and fb.shape == info.shape == (n,)
                    and (fb < 7).all() and (info >= 0).all(), "bad measured statistics")
            z = dict(fb=fb.astype(int), V=info)
            for p in PROPOSALS:
                v = arrays[name+"_"+p]
                require(v.shape == (n, 3) and np.isin(v[:, 0], np.arange(7)).all()
                        and np.isfinite(v).all() and (v[:, 2] > 0).all(), "invalid candidate")
                z[p] = v
            if name == "calibration":
                require(calibrate(z, cost) == policy["thresholds"], "changed calibration")
            else:
                rows, blocks, cases = score_one(name, z, cost, policy)
                expected_rows.extend(rows)
                parents.extend(blocks)
                events.extend(cases)
    for r in read(out/(PREFIX+"thresholds.csv")):
        target = policy["thresholds"][r["proposal"]][r["rule"]]
        require(np.isclose(target, float(r["threshold"]), rtol=1.e-9) and
                r["policy_sha"] == receipt["policy_sha"], "missing threshold or changed policy")
    compare(out/(PREFIX+"summary.csv"), expected_rows)
    compare(out/(PREFIX+"parents.csv"), parents)
    compare(out/(PREFIX+"switches.csv"), events)
    print("PASS all public decision statistics, threshold ranks, switches and 10,000 parent draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path, default=TABLES)
    args = parser.parse_args()
    if args.work is not None:
        if args.source is None or args.out == TABLES:
            parser.error("generate with --source, --work and a separate --out containing score tables")
        export(args.source, args.work, args.out)
    replay(args.out)
