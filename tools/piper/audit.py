"""Reaggregate public PiPER-H results by independent parent. NumPy only."""
import argparse
from collections import defaultdict
import itertools
from pathlib import Path

import numpy as np
from tools.bench.replay import ROOT, check, read_csv, write_table

MODES = {"independent", "local", "chain", "chain_flat", "dense", "shuffle"}
METRICS = ("absolute_mrad", "delta_mrad", "regret_mrad", "track200_mrad")
MOTIONS = ("single", "staggered", "full")


def table(rows, tests):
    parent = {}
    for r in rows:
        i = int(r["parent"])
        key = r["method"], i, r["motion"]
        check(i in tests and tests[i] == r["split"] and key not in parent, "parent, split or duplicate")
        values = np.array([float(r[k]) for k in METRICS])
        check(np.all(np.isfinite(values)) and min(values) >= 0, "invalid metric")
        parent[key] = values
    methods = {m for m, _, _ in parent}
    check(set(parent) == set(itertools.product(methods, tests, MOTIONS)), "missing trajectory")
    return {m: {i: np.stack([parent[m, i, t] for t in MOTIONS]).mean(0)
                for i in tests} for m in methods}


def audit(folder):
    def data(name):
        return read_csv(folder/f"p11_arm_{name}.csv")
    parents = data("parents")
    check(len(parents) == 384 and len({r["sha256"] for r in parents}) == 384
          and all(int(r["parent"]) == i and int(r["branches"]) == 21
                  and int(r["exit"]) == 0 and int(r["exact_replays"]) == 3
                  for i, r in enumerate(parents)), "parent manifest")
    tests = {int(r["parent"]): r["split"] for r in parents if r["split"] != "train"}
    check(len(tests) == 192 and len(set(tests.values())) == 6, "development splits")
    jobs = data("graph_jobs")
    expected = set(itertools.product(MODES, (5101, 5102, 5103)))
    check(len(jobs) == 18 and {(r["mode"], int(r["seed"])) for r in jobs} == expected,
          "training inventory")
    samples = defaultdict(set)
    for r in jobs:
        check(int(r["updates"]) == 20000 and int(r["batch"]) == 32
              and int(r["active_parameters"]) == (4753 if r["mode"] == "independent" else 13969)
              and 0 < float(r["sampled_max_grad"]) < np.inf, "budget")
        samples[r["seed"]].add(r["sample_sha"])
    check(len({r["input_sha"] for r in jobs}) == 1 and all(len(s) == 1 for s in samples.values()),
          "model inputs or parent schedules differ")
    graph = table(data("graph_trajectories"), tests)
    ridge = table(data("ridge_trajectories"), tests)
    check(set(graph) == MODES and "ridge_chain" in ridge, "missing baseline")
    reported = {(r["split"], r["metric"]): r for r in data("graph_paired")
                if r["method"] == "chain" and r["reference"] == "local"}
    rows = []
    for split in sorted(set(tests.values())):
        pid = sorted(i for i in tests if tests[i] == split)
        check(len(pid) == 32, "cell count")
        indices = np.random.default_rng(111217).integers(0, 32, (10_000, 32))
        x = np.stack([graph["chain"][i] for i in pid])
        for reference in ("independent", "local", "chain_flat", "dense", "shuffle",
                          "ridge_independent", "ridge_chain", "ridge_dense"):
            source = ridge if reference.startswith("ridge") else graph
            y = np.stack([source[reference][i] for i in pid])
            diff = x-y
            lo, hi = np.quantile(diff[indices].mean(1), [.025, .975], axis=0)
            for j, metric in enumerate(METRICS):
                if reference == "local":
                    r = reported[split, metric]
                    np.testing.assert_allclose([diff[:, j].mean(), lo[j], hi[j]],
                        [float(r[k]) for k in ("mean_diff", "lower95", "upper95")], atol=1e-7, rtol=0)
                rows.append(dict(split=split, method="chain", reference=reference, metric=metric,
                                 parents=len(pid), avg=x[:, j].mean(), baseline=y[:, j].mean(),
                                 mean_diff=diff[:, j].mean(), lower95=lo[j], upper95=hi[j]))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, default=ROOT/"results")
    cli.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    a = cli.parse_args()
    result = audit(a.tables)
    write_table(a.out/"p11_arm_graph_contrasts.csv", result)
    print("384 simulated parents, 18 training jobs, 24 paired estimates checked,", len(result), "rows")
