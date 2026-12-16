"""Independently replay AS-P12H through the original gates and a high-inertia limit."""
import csv
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from p11_dag import locked
import p11_tasks
from p12_alt import CASES, WORK, ROOT, check, plant
from p12_alt_score import disjoint, save, source, summary, winners


def gate_check(case, data, size):
    suffix = "_pilot" if size == 32 else ""
    with (ROOT/"results"/f"p12_alt_gate{suffix}.csv").open(encoding="utf8") as f:
        actual = [r for r in csv.DictReader(f) if r["case"] == case]
    # Bind our in-memory inputs to the original P11D gate in this process only.
    # No P11 data set or source is edited or opened.
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        work = Path(temp)
        np.savez(work/f"{case}_physics.npz", G0=data["G0"])
        np.savez(work/f"{case}_wide.npz", G1=data["G1"])
        with patch.object(p11_tasks, "load", return_value=data), patch.object(p11_tasks, "WORK", work):
            expected = p11_tasks.gate(case)
    check(len(expected) == len(actual) == 32, "gate row count")
    same = ("task firmware ties parents histories pairs same_menu_pairs matched_pairs matched_parents "
            "different best_fixed A1 A2 A3 A4 joint").split()
    numeric = ("different_frac tie_mrad max_share fixed_mrad oracle_mrad H_mrad sd_AA_mrad MDD_mrad "
               "G0_mrad G1_mrad G1_minus_G0_mrad fraction_H opt_0 opt_1 opt_2 opt_3 opt_4 opt_5 opt_6").split()
    roundoff = 0
    for old, new in zip(expected, actual):
        if float(new["H_mrad"]) == 0:
            check(abs(float(old["H_mrad"])) < 1e-11 and new["fraction_H"] == new["A3"] == "NA",
                  "contradictory zero-margin check")
            if old["A3"] != new["A3"]:
                roundoff += 1
                old = dict(old, A3="NA", fraction_H="NA")
        check(all(str(old[k]) == new[k] for k in same), "changed gate definition")
        for k in numeric:
            if old[k] == "NA":
                check(new[k] == "NA", "missing denominator")
            else:
                check(np.isclose(float(old[k]), float(new[k]), atol=1e-9, rtol=1e-8), k)
    return len(expected), roundoff


def physical(data, held):
    """Numerical limit only. This auxiliary forward check never changes gate scores."""
    initial = plant.start(data["rx"][:, :, 0])
    params = data["params"].copy()
    if held:
        # An effectively immovable load approaches the constrained motion for this short tape.
        params[:, 4] = 1e12
    observed = data["rx"][:, :, 0]
    _, cut, _ = plant.simulate(initial, params, observed[:, None])
    cut = cut[:, 0]
    replay = plant.simulate(cut, data["params"], data["plan"], data["gain"])[0]
    error = float(np.max(np.abs(replay-data["labels"])))
    if held:
        check(error < 1e-7, "large inertia limiting trajectory changed")
    else:
        check(error == 0, "free simulation is not reproducible")
    return dict(limit_inertia_kg_m2=1e12 if held else "NA", max_q_cut_rad=np.max(abs(cut[:, 2]-data["cut"][:, 2])),
                max_v_cut_rad_s=np.max(abs(cut[:, 3]-data["cut"][:, 3])),
                max_release_gap_rad=error, branches=len(params)*7)


def paired(case, data):
    """Compact public sufficient statistics, including parents with zero matched pairs."""
    s = summary(data)
    rows = []
    for task in range(1, 5):
        flag = s["pid"] % 4 == task-1
        threshold = np.quantile(abs(s["aa"][flag]), .95)
        strict = disjoint(winners(s["J"], None))
        tolerant = disjoint(winners(s["J"], threshold))
        for pid in np.unique(s["pid"][flag]):
            ids = s["pid"] == pid
            exact = ids & s["exact"]
            loose = ids & s["approx"]
            memory = exact & s["same_other"] & (s["z"] > 1e-9)
            pid_loop = ids & (s["law"] == "PID")
            rows.append(dict(case=case, task=task, parent=pid, attempts=ids.sum(),
                             exact=exact.sum(), exact_diff=(strict & exact).sum(),
                             exact_tied=(tolerant & exact).sum(), approximate=loose.sum(),
                             approximate_diff=(tolerant & loose).sum(),
                             pid_exact=(pid_loop & exact).sum(), pid_strict_diff=(strict & exact & pid_loop).sum(),
                             pid_approximate=(pid_loop & loose).sum(),
                             pid_approximate_diff=(tolerant & loose & pid_loop).sum(),
                             integral=memory.sum(), isolated_tied=(memory & tolerant).sum(),
                             exact_forced_sum_mrad=s["forced"][exact].sum(),
                             exact_half_effect_sum_mrad=s["half"][exact].sum(),
                             oracle_mrad=s["J"][ids].min(-1).mean(), mean_AA_mrad=s["aa"][ids].mean(),
                             G0_mrad=s["G0"][ids].mean(), G1_mrad=s["G1"][ids].mean(),
                             **{f"avg_cost_{k}_mrad": c for k, c in enumerate(s["J"][ids].mean((0, 1)))}))
    return rows


if __name__ == "__main__":
    plant.WORK = WORK/"free_kernel"
    with locked(WORK):
        records, audits = [], []
        for name, (_, held) in CASES.items():
            pilot, early = gate_check(name, source(name, 32), 32)
            batch = source(name, 512)
            full, late = gate_check(name, batch, 512)
            audits.append(dict(case=name, pilot_gate_rows=pilot, full_gate_rows=full,
                               pilot_A3_roundoff=early, full_A3_roundoff=late, **physical(batch, held)))
            records.extend(paired(name, batch))
            print(audits[-1], flush=True)
            del batch
        check(len(records) == 2048, "dropped parent")
        save("parents", records)
        save("checks", audits)
