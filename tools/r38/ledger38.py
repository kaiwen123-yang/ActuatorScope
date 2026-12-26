"""Non-destructive cross-wave check. Never edits or backfills an R37 receipt."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HOME/"tools/r37"))
from reconcile37 import catalog
from base37 import D, get, sha, write


def attempted(path, catalog_all, subset):
    name = path.name.split(".prior")[0]
    assert name in catalog_all, name
    rec = get(path)
    assert rec["status"] in ("error", "blocked")
    assert rec["wave"] == catalog_all[name][0]
    return name, name in subset, rec


def check(pair):
    name, ref = pair
    p = D/name
    assert p.is_file() and not p.is_symlink() and sha(p) == ref, name
    return p.stat().st_size


def main():
    assert not os.environ.get("PYTHONOPTIMIZE") and __debug__
    jobs, waves, scheduled = catalog(103)
    subset = catalog(72)[0]
    records = {k: get(D/"state"/(k+".json")) for k in jobs}
    historic = []
    for path in sorted((D/"state").glob("*.prior*.json")):
        name, in_scope, rec = attempted(path, jobs, subset)
        historic.append(dict(attempt=path.stem, wave=rec["wave"], now=records[name]["status"],
                             inside_first_72=in_scope, status=rec["status"],
                             log_retained=bool(rec.get("log") and (D/"logs"/rec["log"]).is_file())))
    outputs, incomplete, planned_by_wave = {}, {}, Counter()
    unchanged = 0
    drift = defaultdict(list)
    training = defaultdict(Counter)
    for name, (wave, job) in jobs.items():
        r = records[name]
        assert r["job"] == job
        if r["status"] == "blocked":
            assert r["after"] == job["after"] and any(records[k]["status"] != "ok" for k in r["after"])
        else:
            assert r["wave"] == wave
        if r["status"] != "ok":
            assert len(job["out"]) == 1 and job["out"][0].startswith("audit/")
            incomplete[name] = dict(status=r["status"], wave=wave, missing=job["out"])
            assert not (D/job["out"][0]).exists()
            continue
        assert r["rc"] == 0 and r["end"] >= r["start"] and (D/"logs"/r["log"]).is_file()
        assert set(job["out"]) == set(r["outputs"])
        for k in job.get("after", []):
            assert records[k]["status"] == "ok" and records[k]["end"] <= r["start"]
            planned_by_wave[wave] += 1
        entry = job["args"][0]
        if sha(HOME/"tools/r37"/entry) != r["source"]:
            drift[entry+"@"+r["source"]].append(name)
        else:
            unchanged += 1
        outputs.update(r["outputs"])
        if wave in {"wave6", "wave23", "wave48", "wave61", "wave91"}:
            for file in job["out"]:
                if file.endswith(".pt"):
                    m = get((D/file).with_suffix(".json"))
                    assert m["sha"] == r["outputs"][file]
                    training[wave].update(weights=1, steps=m.get("steps", m.get("updates")), epochs=len(m["curve"]))
    assert len(outputs)+len(incomplete) == scheduled
    assert set(incomplete) == {"r37_all_receipts","all_outputs","reconcile_every_stage","complete_receipts"}
    with ThreadPoolExecutor(5) as pool:
        size = sum(pool.map(check, outputs.items()))
    missing_in_prior = [e["attempt"] for e in historic if not e["inside_first_72"]]
    assert {a.split(".prior")[0] for a in missing_in_prior} == {"primary_review"}
    assert sum(g["weights"] for g in training.values()) == 99
    assert sum(g["steps"] for g in training.values()) == 239616
    summary = dict(registered=len(jobs), waves=len(waves), states=Counter(r["status"] for r in records.values()),
                   dependencies=sum(z["edges"] for z in waves.values()), verified_edges=sum(planned_by_wave.values()),
                   files=scheduled, verified=len(outputs), verified_bytes=size, non_success=incomplete, training=training,
                   old_attempts=historic, out_of_scope_for_72=missing_in_prior, entrypoint_current=unchanged,
                   entrypoint_changed={k:sorted(v) for k,v in drift.items()},
                   recorded_outputs_sha256=hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest())
    write(HOME/"experiments/r38/r37_ledger.json", summary)
    print(summary["states"], len(outputs), size, summary["verified_edges"], missing_in_prior, dict(training))


if __name__ == "__main__":
    main()
