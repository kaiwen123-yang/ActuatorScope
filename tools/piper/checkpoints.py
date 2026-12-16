"""AS-P11IT2. Fixed-budget transfer sensitivity to single-axis stopping time.

Reuses AS-P11IT's random and 2500-step controls. No target-domain selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.bench.replay import ROOT, check, read_csv, write_table
from tools.p11_arm_sim import assets, sha
from tools.p11_dag import locked
from tools.piper.graph import SEEDS, digest
from tools.piper.score import load_data, metrics
from tools.piper.transfer import (REGIMES, STEPS, arm_data, calibrate, fit, make_schedule,
                                  pretrained, single_axis)


def load_stage(base, seed, stage):
    job = base/"train"/f"fork_{seed}_20000"
    tag = json.loads((job/"train.done").read_text())
    check(tag["seed"] == seed and tag["model"] == "fork" and tag["exit_code"] == 0
          and tag["step"] == 20000 and tag["hardware_feedback"] is False, "incomplete source")
    check(tag["outputs"]["curve.json"] == sha(job/"curve.json"), "source history")
    curve = json.loads((job/"curve.json").read_text())
    best_step = min(curve, key=lambda r: r["validation_mrad"]+1.5*r["delta_mrad"])["step"]
    check(tag["best_step"] == best_step, "validation selection")
    weight = job/("best.pt" if stage == "source_best" else "last.pt")
    check(tag["outputs"][weight.name] == sha(weight), "source weight")
    state = torch.load(weight, map_location="cpu", weights_only=True)
    check(state["step"] == (best_step if stage == "source_best" else 20000)
          and state["config"] == tag["config_sha"], "source checkpoint")
    return state["model"], state["step"], tag["outputs"][weight.name]


def differences(scores, splits):
    # Resample equal numbers of independent parents in each of the six development strata.
    groups = sorted(set(splits)-{"train"})
    ids = np.stack([np.flatnonzero(splits == group) for group in groups])
    check(ids.shape == (6, 32), "evaluation folds")
    draws = np.random.default_rng(111217).integers(0, 32, (6, 10_000, 32))
    rows = []
    for regime in REGIMES:
        for metric in ("absolute_mrad", "delta_mrad", "regret_mrad", "track200_mrad"):
            def panel(name):
                return np.stack([scores[regime, name, seed][metric][ids].mean(-1) for seed in SEEDS])
            for name in ("source_best", "final"):
                current = panel(name)
                for ref in ("random", "pretrained", "source_best"):
                    if ref == name:
                        continue
                    baseline = panel(ref)
                    diff = current-baseline
                    paired = diff.mean(0)
                    bootstrap = paired[np.arange(len(groups))[:, None, None], draws].mean(2)
                    for i, group in enumerate(groups+["pooled"]):
                        sel = i if group != "pooled" else slice(None)
                        boot = bootstrap[i] if group != "pooled" else bootstrap.mean(0)
                        lo, hi = np.quantile(boot, [.025, .975])
                        values = diff[:, sel].reshape(len(SEEDS), -1).mean(1)
                        rows.append(dict(regime=regime, checkpoint=name, reference=ref,
                                         metric=metric, split=group, parents=paired[sel].size,
                                         avg=current[:, sel].mean(), baseline=baseline[:, sel].mean(),
                                         mean_diff=paired[sel].mean(), lower95=lo, upper95=hi,
                                         **{f"diff_{s}": v for s, v in zip(SEEDS, values)}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT/"local")
    p.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--source", type=Path, default=ROOT/"local/p11")
    a = p.parse_args()
    root = a.cache/"transfer"
    jobs = read_csv(a.out/"p11_arm_transfer_jobs.csv")
    check(len(jobs) == 18 and all(int(r["updates"]) == STEPS for r in jobs), "early controls")
    manifest = a.out/"p11_arm_parents.csv"
    splits, x, y = load_data(a.cache, manifest, assets(a.assets, False))
    train = np.flatnonzero(splits == "train")
    source, src_sha = single_axis(a.source)
    arm = arm_data(x, y, splits == "train")
    last = x["received"][:, :, -1, None, None, :]
    deps = [Path(__file__).with_name("transfer.py"), Path(__file__).with_name("score.py"),
            ROOT/"tools/fork/model.py", manifest]
    lineage = digest([sha(f) for f in deps], src_sha, torch.__version__, np.__version__)
    logs, scores = [], {}
    for seed in SEEDS:
        _, original = pretrained(a.source, seed)
        for stage in ("random", "pretrained", "source_best", "final"):
            new = stage in ("source_best", "final")
            if new:
                weights, source_step, sha_weights = load_stage(a.source, seed, stage)
                sig = digest(lineage, sha_weights, sha(Path(__file__)))
            else:
                weights = None
                sig = digest(lineage, original if stage == "pretrained" else "random")
            for regime in ("zero", "full_head", "end_to_end"):
                single = regime == "zero"
                draws = make_schedule(seed, np.arange(384) if single else train,
                                      8 if single else 3, 1 if single else 6, STEPS)
                run = root/f"{regime}_{stage}_{seed}"
                with locked(run):
                    if not new:
                        check((run/"train.done").is_file(), "missing old control, run AS-P11IT")
                    output, summary = fit(run, arm, source if single else arm, draws, seed,
                                          regime, weights, sig, False)
                if new:
                    logs.append(dict(**summary, checkpoint=stage, source_updates=source_step,
                                     source_checkpoint=sha_weights))
                else:
                    entry = [r for r in jobs if r["regime"] == regime and r["encoder"] == stage
                             and int(r["seed"]) == seed]
                    check(len(entry) == 1 and entry[0]["prediction_sha"] == summary["prediction_sha"],
                          "control result mismatch")
                scores[regime, stage, seed] = metrics(output+last, y)
                if single:
                    scores["short", stage, seed] = metrics(calibrate(output, arm, train)+last, y)
    write_table(a.out/"p11_arm_checkpoint_jobs.csv", logs)
    write_table(a.out/"p11_arm_checkpoint_scores.csv", differences(scores, splits))


if __name__ == "__main__":
    main()
