"""AS-P07A. Read-only replay of frozen policies. No task telemetry or task labels."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations

import jax
import numpy as np
from scipy.io import loadmat

import p07_active as policy


def read(name):
    with (policy.RESULTS/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(split, frozen, report):
    train = split == "train"
    file = policy.LOCAL/"orth/train_equal.mat" if train else policy.OUT/"confirm_probes.mat"
    task = [r for r in read("mismatch_manifest.csv" if train else "p07_manifest.csv")
            if r["split"] == split]
    probes = [r for r in read("equal_manifest.csv") if r["split"] == split] if train else \
        read("p07_probe_manifest.csv")
    ref = policy.task_reference(split)
    original = {r["parent_id"]: r["raw_plan_sha256"] for r in read("mismatch_branches.csv")
                if r["split"] == "train" and int(r["index"]) == 1}
    n = len(ref)
    assert n == len(probes) == len(task)//4
    width = 2 if train else 4
    assert np.array_equal(ref, np.repeat(ref[::width], width, axis=0))
    for i, row in enumerate(probes):
        assert int(row["local_column"]) == i+1 and row["plan_sha256"] == policy.MENU
        assert int(row["shared_ms"]) == 68
        for r in task[4*i:4*i+4]:
            assert (row["parent_id"], row["source"]) == (r["parent_id"], r["source"])
            expected = original[r["parent_id"]] if train else r["reference_sha256"]
            assert sha256(ref[i].astype("<f4").tobytes()).hexdigest() == expected
    previous = read(f"p07_active_{split}.csv")
    with np.load(policy.OUT/f"{split}_ids.npz", allow_pickle=False) as a:
        ids = {k: a[k] for k in policy.POLICIES}
    with np.load(policy.OUT/f"{split}_cal.npz", allow_pickle=False) as a:
        assert set(a.files) == set(ids) | {k+"_ids" for k in ids}
        for k in ids:
            assert np.array_equal(ids[k], a[k+"_ids"]) and np.isfinite(a[k]).all()
            assert a[k].shape == (2, n, 6) and np.all(a[k][..., 3:] > 0.)
            for j, view in enumerate(("nominal", "stress")):
                row = next(r for r in previous if r["policy"] == k and r["view"] == view)
                assert sha256(ids[k][j].astype("<i4").tobytes()).hexdigest() == row["choices_sha"]
                assert sha256(a[k][j].astype("<f4").tobytes()).hexdigest() == row["estimate_sha"]
                assert list(np.bincount(ids[k][j], minlength=4)) == [int(row[f"probe{p}"]) for p in range(4)]
        for first, second in combinations(ids, 2):
            keep = ids[first] == ids[second]
            assert np.array_equal(a[first][keep], a[second][keep])
    assert np.unique(ids["fixed"]).size == 1
    assert np.all(ids["random"] == np.repeat(ids["random"][:1, ::width], width, axis=1))
    assert np.all(np.bincount(ids["random"][0], minlength=4) == n//4)
    plan = loadmat(file, variable_names=["plan"])["plan"]
    assert sha256(plan.astype("<f4").tobytes(order="F")).hexdigest() == policy.MENU
    pre = np.stack([loadmat(file, variable_names=[key])[key][:68, :6, :, 0].transpose(2, 0, 1).copy()
                    for key in ("past", "stress")])
    value, info = policy.scores(pre.astype(float), plan.T.astype(float), ref.astype(float), train)
    for v, view in enumerate(("nominal", "stress")):
        ordered = np.sort(value[v], axis=1)
        margin = ordered[:, -1]-ordered[:, -2]
        chosen = ids["value"][v]
        drift = value[v].max(1)-value[v, np.arange(n), chosen]
        report.append(dict(split=split, view=view, parent_sources=n, fixed=int(ids["fixed"][v, 0]),
                           replay_value_changes=int((chosen != value[v].argmax(1)).sum()),
                           replay_info_changes=int((ids["info"][v] != info[v].argmax(1)).sum()),
                           replay_gap_mean_mrad=margin.mean(), replay_gap_median_mrad=np.median(margin),
                           replay_gap_le_1e_6=int(np.count_nonzero(margin <= 1e-6)),
                           replay_gap_le_1e_4=int(np.count_nonzero(margin <= 1e-4)),
                           max_replay_value_loss_mrad=drift.max(),
                           mean_replay_value_loss_mrad=drift.mean()))
        print(report[-1])
        for i, row in enumerate(probes):
            frozen.append(dict(split=split, view=view, local_column=i+1, parent_id=row["parent_id"],
                               source=row["source"], **{k: int(ids[k][v, i]) for k in ids}))


def main(write):
    assert jax.default_backend() == "cpu" and jax.config.jax_enable_x64
    frozen, report = [], []
    for split in ("train", "confirm"):
        audit(split, frozen, report)
    if write:
        for name, rows in (("ids", frozen), ("check", report)):
            with (policy.RESULTS/f"p07_probe_{name}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
