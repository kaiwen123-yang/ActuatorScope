"""AS-P13QD. Separate oracle support from actual cost, tail and switching harm."""
import argparse
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, pick, require, write
from tools.risk13.score import hash_json, paired, save_or_check, tail
from .decision import actions, calibrate, suggestions, harm_statistic
from .rank import CFG, lock_check
from .prepare import ROOT, SPLITS, load


TABLES = ROOT/"results"
PREFIX = "p13_diverse_"
STAGES = ("calibration", "validation", "Q", "R", "S")
OLD = "p13_risk_stats.npz"
STATS = PREFIX+"stats.npz"
RECEIPT = PREFIX+"receipt.json"
TOL = CFG["tol"]
REFERENCES = ("GN4", "prior", "direct_novel_rank", "fused")


def old_data(z, split):
    get = lambda key: z[split+"_"+key]
    old = get("world_choice")
    return dict(first=get("G0").astype(int), cost8=get("cost8").astype(int),
                gn=get("GN4").astype(int), prior=get("full_point"), gain=get("gain"),
                vote=np.stack([(old==k).sum(1) for k in range(7)], axis=1))


def export(work, out):
    policy = lock_check(work)
    archive, signatures = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    with np.load(TABLES/OLD, allow_pickle=False) as z:
        for split in STAGES:
            run = work/split
            p = run/"prediction.npz"
            meta = json_read(run/"prediction.done")
            chunks = json_read(run/"set.done")
            require(meta["exit"] == chunks["exit"] == 0 and digest(p) == meta["prediction"] and
                    meta["config"]["inputs"] == hash_json(chunks), "forecast digest")
            with np.load(p, allow_pickle=False) as h:
                if split == "S":
                    require(meta["config"]["policy"] == chunks["policy"] == policy and
                            all(r["config"]["policy"] == policy for r in chunks["pieces"]), "unlocked S")
                    for key in h.files:
                        archive[split+"_"+key] = h[key]
                    archive[split+"_J"] = load(work, split, "_cost")["J"]
                else:
                    for name, d in old_data(z, split).items():
                        np.testing.assert_array_equal(d, h[name])
                    for key in ("kernel", "direct", "fused"):
                        archive[split+"_"+key] = h[key]
            signatures[split] = dict(forecast=meta, parts=chunks)
    require(all(v.dtype.kind in "iuf" and np.isfinite(v).all() for v in archive.values()), "invalid simplex")
    np.savez_compressed(out/STATS, **archive)
    write(out/RECEIPT, dict(models=json_read(work/"models.lock"), stream=json_read(work/"inputs.lock"),
                            policy=json_read(work/"choice.lock"), key=policy, inputs=signatures,
                            data=digest(out/STATS), old=digest(TABLES/OLD)))


def datasets(out):
    r = json_read(out/RECEIPT)
    require(hash_json(r["policy"]) == r["key"] and hash_json(r["models"]) == r["policy"]["models"]
            and hash_json(r["stream"]) == r["models"]["features"], "lock hash")
    require(digest(out/STATS)==r["data"] and digest(TABLES/OLD)==r["old"], "wrong scores")
    with np.load(out/STATS, allow_pickle=False) as a, np.load(TABLES/OLD, allow_pickle=False) as old:
        for split in STAGES:
            s = r["inputs"][split]
            require(hash_json(s["parts"]) == s["forecast"]["config"]["inputs"] and
                    s["forecast"]["config"]["models"] == r["policy"]["models"], "signature")
            d = {k[len(split)+1:]:a[k] for k in a.files if k.startswith(split+"_")}
            if split == "S":
                require(s["parts"]["policy"] == s["forecast"]["config"]["policy"] == r["key"] and
                        r["policy"]["new_root"] == 13121672 and len(s["parts"]["pieces"]) == 32,
                        "unlocked S")
                j = d.pop("J")
            else:
                require(hash_json(s["forecast"]) == r["policy"]["forecasts"][split], "changed old scores")
                d.update(old_data(old, split))
                j = old[split+"_J"]
            n = (SPLITS[split][1]-SPLITS[split][0])*8
            require(j.shape == (n, 7) and all(np.isfinite(v).all() for v in d.values()), "data size")
            thresholds = r["policy"]["cutoffs"]
            if split == "calibration":
                require(calibrate(d, j) == thresholds, "changed threshold")
            yield split, d, j, thresholds


def support(d, regret):
    voted = d["vote"] > 0
    oracle = np.min(np.where(voted, regret, np.inf), axis=1)
    missing = oracle > TOL
    count = (~voted).sum(1)
    require((count[missing] > 0).all(), "invalid missing action")
    # Exact random baseline, not a Monte Carlo draw. Use GN4 when there is no vacancy.
    chance = (~voted)/np.maximum(1, count[:, None])
    chance[count == 0] = np.eye(7)[d["gn"][count == 0]]
    return voted, oracle, missing, count, chance


def offer_summary(split, d, e):
    voted, old, missing, count, chance = support(d, e)
    new = suggestions(d)
    n = len(e)//8
    gray = pick(e, d["gn"])
    task = np.repeat(np.arange(n)%4+1, 8)
    for t in range(5):
        b = task == t if t else task > 0
        holes = b & missing
        for m in (*new, "random_unvoted"):
            if m == "random_unvoted":
                expanded = (np.minimum(old[:, None], e)*chance).sum(1)
                correct = (chance*(e<=TOL)).sum(1)
                unconditional = (chance*e).sum(1)
                # The oracle may choose between GN4 and the sampled action.
                potential = (chance*np.maximum(gray[:, None]-e, 0.)).sum(1)
                fresh = count > 0
            else:
                chosen = new[m]
                fresh = ~pick(voted, chosen)
                expanded = np.minimum(old, pick(e, chosen))
                correct = (pick(e, chosen) <= TOL).astype(float)
                unconditional = pick(e, chosen)
                potential = np.maximum(gray-unconditional, 0.)
                if m.endswith("_novel"):
                    require(np.array_equal(fresh, count > 0), "unsupported candidate count")
            yield dict(split=split, task=t, method=m, histories=int(b.sum()), parents=int(b.sum())//8,
                       missing=int(holes.sum()), missing_parents=int(holes.reshape(n, 8).any(1).sum()),
                       all_seven_voted=int((b & (count == 0)).sum()), offers=int((b & fresh).sum()),
                       hits=correct[holes].sum(), old_oracle_mrad=old[b].mean(),
                       expanded_oracle_mrad=expanded[b].mean(),
                       unsupported_only_mrad=unconditional[holes].mean() if holes.any() else "NA",
                       unconditional_mrad=unconditional[b].mean(),
                       oracle_GN4_or_extra_mrad=(gray[b]-potential[b]).mean(),
                       oracle_gain_mrad=potential[b].mean(),
                       gain_from_holes_mrad=potential[holes].sum()/b.sum())


def evaluate(split, d, j, q):
    choices = list(actions(d, q))
    n = len(j)//8
    best = j.min(1)
    e = j-best[:, None]
    voted, old, missing, count, chance = support(d, e)
    losses = {m:pick(e, a) for m, a, _, _ in choices}
    gn = losses["GN4"]
    draws = np.random.default_rng(CFG["bootstrap"]).integers(n, size=(10000, n))
    rows = dict(summary=[], supports=list(offer_summary(split, d, e)), parents=[], cases=[], pairs=[])
    offset = SPLITS[split][0]
    for i in range(n):
        sl = slice(i*8, i*8+8)
        rows["parents"].append(dict(split=split, parent=i+offset, task=1+i%4, missing=int(missing[sl].sum()),
                                   oracle_mrad=best[sl].mean(), **{m:v[sl].mean() for m, v in losses.items()}))
    for m, a, proposed, t in choices:
        value = losses[m]
        changed = a != d["gn"]
        better, hurt = value < gn-TOL, value > gn+TOL
        new = ~pick(voted, a)
        if t is not None:
            critical = harm_statistic(d, proposed, j)
            np.testing.assert_array_equal(critical > t, hurt.reshape(n, 8).any(1))
        for task in range(5):
            inside = np.repeat((np.arange(n)%4+1)==task, 8) if task else np.ones(len(j), bool)
            selected = inside & changed
            absent, present = inside & missing, inside & ~missing
            k, tail_mean = tail(value[inside])
            rows["summary"].append(dict(
                split=split, task=task, method=m, parents=int(inside.sum())//8, histories=int(inside.sum()),
                tracking_mrad=(value+best)[inside].mean(), regret_mrad=value[inside].mean(),
                tail_n=k, tail_mrad=tail_mean, maximum_mrad=value[inside].max(),
                over5=int((value[inside] > 5).sum()), threshold=t if t is not None else "NA",
                missing=int(absent.sum()), missing_correct=int((value[absent] <= TOL).sum()),
                missing_mrad=value[absent].mean() if absent.any() else "NA",
                missing_selected_novel=int(new[absent].sum()), selected_novel=int(new[inside].sum()),
                changed=int(selected.sum()), better=int(better[inside].sum()), hurt=int(hurt[inside].sum()),
                hurt_parents=int(hurt[inside].reshape(-1, 8).any(1).sum()),
                harm_given_change=hurt[selected].mean() if selected.any() else "NA",
                hurt_when_supported=int(hurt[present].sum()),
                delta_supported_mrad=(value-gn)[present].mean(),
                delta_missing_mrad=(value-gn)[absent].mean() if absent.any() else "NA",
                harm_mrad=np.maximum(0., value[inside]-gn[inside]).mean(),
                benefit_mrad=np.maximum(0., gn[inside]-value[inside]).mean()))
        for ref in REFERENCES:
            rows["pairs"].append(dict(split=split, method=m, reference=ref, parents=n,
                **paired(value, losses[ref], draws), tail_diff_mrad=tail(value)[1]-tail(losses[ref])[1]))
    candidates = suggestions(d)
    chosen = {m:a for m, a, _, _ in choices}
    for i in np.flatnonzero(missing | (chosen["direct_novel_rank"] != d["gn"])):
        rows["cases"].append(dict(split=split, parent=i//8+offset, history=i%8, task=1+(i//8)%4,
                                  missing=int(missing[i]), votes=" ".join(map(str, d["vote"][i])),
                                  best=int(j[i].argmin()), vacant=int(count[i]), GN4=d["gn"][i],
                                  proposed=candidates["direct_novel"][i], chosen=chosen["direct_novel_rank"][i],
                                  GN4_mrad=gn[i], forced_mrad=losses["direct_novel"][i],
                                  chosen_mrad=losses["direct_novel_rank"][i]))
    return rows


def run(out, work):
    if work:
        require(out != TABLES, "provide separate output directory")
        export(work, out)
    tables = {}
    for split, d, j, thresholds in datasets(out):
        if split != "calibration":
            for key, vals in evaluate(split, d, j, thresholds).items():
                tables.setdefault(key, []).extend(vals)
    for k, rows in tables.items():
        save_or_check(out/f"{PREFIX}{k}.csv", rows, work is not None)
    if work:
        write(out/"score.done", dict(outputs={f.name:digest(f) for f in out.glob(PREFIX+"*")},
                                     exit=0, source=digest(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=TABLES)
    a = p.parse_args()
    run(a.out, a.work)
