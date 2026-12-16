"""Score only the frozen 2048-parent free-motion precision diagnostic."""
import json
from pathlib import Path

from p13_contact import gates, plant, check, LOCK, BLOCK, locked, record, now, np
from p13_contact_score import (STRATA, average, controls, divide, draws, gates_for, mechanisms,
                               parent_scores, ratio, save)
from p13_contact_precision import (CAUSES, SEED, SIZE, STAGES, WORK, signature)

READOUTS = ("slots", "fresh", "ten_feedback", "ten_complete")


def load():
    meta = json.loads((WORK/"precision.done").read_text())
    code = signature()
    check(meta["exit"] == 0 and meta["code"] == code and meta["lock"] == plant.digest(LOCK),
          "signature mismatch")
    check(len(meta["jobs"]) == SIZE//BLOCK, "missing block")
    pieces = []
    for i, job in enumerate(meta["jobs"]):
        path = WORK/f"block_{i*BLOCK:04}.npz"
        check(job["config"] == dict(root=SEED, start=i*BLOCK, count=BLOCK, code=code)
              and job["exit"] == 0 and not job["hardware"] and job["sha256"] == plant.digest(path)
              and job == json.loads(path.with_suffix(".done").read_text()), "block integrity")
        with np.load(path, allow_pickle=False) as d:
            pieces.append({k: d[k] for k in d.files})
    out = {k: np.concatenate([rows[k] for rows in pieces]) for k in pieces[0]}
    check(np.array_equal(out["pid"], np.arange(SIZE).repeat(4)), "parent set")
    return out


def freshness(task, s, tol, counts):
    n = counts.shape[1]
    for stage in STAGES:
        age = s[stage+"_last_source"]
        fresh = s[stage+"_fresh_count"]
        check(age.min() >= 236 and age.max() <= 238 and fresh.min() >= 1, "missing actual reception")
        for label in ("strict", "tolerance"):
            conflict = gates.disjoint(gates.winners(s["J"], None if label == "strict" else tol))
            baseline = s["shared_"+label+"_slots"]
            for query in READOUTS:
                use = s[stage+"_"+label+"_"+query]
                if query == "slots" and stage == "shared":
                    np.testing.assert_array_equal(use, s["exact" if label == "strict" else "approx"])
                denom = average(use, n)
                num = average(use & conflict, n)
                b = counts@denom
                a = counts@num
                supported = int((denom > 0).sum())
                ci = gates.ci(divide(a, b)) if supported >= 2 else (None, None)
                held = average(s["forced"]*use, n)
                yield dict(task=task, stage=stage, ties=label, window=query, parents=n,
                           attempts=len(use), matched=use.sum(), matched_parents=supported,
                           matched_fraction=use.mean(), common_with_original=(use & baseline).sum(),
                           different=(use & conflict).sum(), rate=ratio(num.sum(), denom.sum()),
                           low=ci[0], high=ci[1], valid_draws=(b > 0).sum(),
                           forced_mrad=ratio(held.sum(), denom.sum()), fresh_A_mean=fresh.mean(),
                           fresh_A_min=fresh.min(), fresh_A_max=fresh.max(),
                           left_before_228_A=(s[stage+"_first_unique"] < 228).sum())


def attribution(task, s, tol):
    for label in ("strict", "tolerance"):
        use = s["exact" if label == "strict" else "approx"]
        strict = gates.disjoint(gates.winners(s["J"], None))
        event = gates.disjoint(gates.winners(s["J"], tol))
        check(np.all(np.isin(s["cause"], np.arange(len(CAUSES)))), "unassigned cause")
        for code, name in enumerate(CAUSES):
            within = s["cause"] == code
            mask = use & within
            yield dict(task=task, ties=label, mechanism=name, attempts=within.sum(), matched=mask.sum(),
                       matched_parents=len(set(s["pid"][mask])), strictly_different=(mask & strict).sum(),
                       non_tie_changes=(mask & event).sum(), forced_mrad=ratio(s["forced"][mask].sum(), mask.sum()),
                       reference_only=((s["state"] == 1) & mask).sum(),
                       reference_and_integral=((s["state"] == 3) & mask).sum(),
                       other_coordinates_differ=((s["state"] == 4) & mask).sum())


def main():
    limits = json.loads(LOCK.read_text())["AA95_mrad"]
    data = load()
    counts = draws(SIZE//4)
    gates_out, fresh, causes, state, parents, methods = [], [], [], [], [], []
    for task in range(1, 5):
        subset = data["pid"] % 4 == task-1
        s = {k: v[subset] for k, v in data.items()}
        tol = limits[f"free_native_{task}"]
        for stage in ("shared", "noise"):
            current = dict(s)
            current["exact"] = s[stage+"_strict_slots"]
            current["approx"] = s[stage+"_tolerance_slots"]
            if stage == "noise":
                current.update(G0=s["noise_G0"], G1=s["noise_G1"])
            for law in STRATA:
                records = current if law == "all" else {k: v[current["law"] == law] for k, v in current.items()}
                rows = gates_for("free_native", task, law, records, tol, counts)
                gates_out.extend(dict(stage=stage, **r) for r in rows)
        fresh.extend(freshness(task, s, tol, counts))
        causes.extend(attribution(task, s, tol))
        state.extend(mechanisms("free_native", task, s, tol))
        methods.extend(controls("free_native", task, s, tol, counts))
        for row in parent_scores("free_native", task, s, tol):
            use = s["pid"] == row["parent"]
            flags = s["noise_tolerance_slots"] & use
            changes = gates.disjoint(gates.winners(s["J"][use], tol))
            parents.append(dict(**row, noise_strict=(s["noise_strict_slots"] & use).sum(),
                                noise_tol=flags.sum(), noise_tied_diff=(flags[use] & changes).sum(),
                                noise_G0=s["noise_G0"][use].mean(), noise_G1=s["noise_G1"][use].mean()))
    check((len(gates_out), len(fresh), len(causes), len(state), len(methods), len(parents))
          == (64, 96, 56, 20, 28, SIZE), "study dimensions")
    hashes = {}
    for key, results in (("gate", gates_out), ("fresh", fresh), ("causes", causes),
                         ("states", state), ("controls", methods), ("parents", parents)):
        hashes[key] = save("precision_"+key, results)
    record(WORK/"scored.json", dict(exit=0, raw=plant.digest(WORK/"precision.done"),
           scorer=plant.digest(Path(__file__)), outputs=hashes, updated=now(), hardware=False))
    for row in gates_out:
        if row["firmware"] == "all":
            print(*(row[k] for k in ("stage", "task", "ties", "matched", "different", "matched_parents",
                                      "A1", "A2", "A3", "A4", "joint")))


if __name__ == "__main__":
    with locked(WORK/"scoring"):
        main()
