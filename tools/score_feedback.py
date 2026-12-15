"""AS-011OV. Preflight all feedback choices before opening simulated outcomes."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from score_orth import DATA, GROUPS, inputs
from score_matched import OUT, VIEWS, csv_rows, digest, require, rms

BASE = DATA / "feedback"
GAINS = (-.25, 0., .25, .5, .75)
N = 1536
SEEDS = (5101, 5102, 5103)
MODELS = {
    "pred": ("wide2", "wide6", "old", "both", "orth", "decision", "gru", "naid", "muonly"),
    "active": ("wide2", "wide6", "old", "both", "gru", "naid", "fixed", "random"),
}
STAMP = BASE / "score_input.sha256"


def write(tag, rows):
    path = OUT / ("fb_score"+tag+".csv")
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def preflight():
    source, names, idx, ref, _ = inputs()
    rows = [r for r in csv_rows("feedback_manifest.csv") if r["split"] == "confirm"]
    require(len(rows) == N, "feedback coverage")
    for i, row in enumerate(rows):
        require(all(row[k] == source[i][k] for k in ("local_column", "parent_id", "trace_id",
                "pair_id", "source", "member", "moving")), "identity")
        require(row["reference_sha256"] == digest(ref[i], "<f4"), "reference")
    fixed = csv_rows("feedback_fixed.csv")
    require(tuple(float(r["gain"]) for r in fixed) == GAINS and
            all(r["split"] == "train" and int(r["histories"]) == 768 for r in fixed), "training")
    best = int(np.argmin([float(r["mean_rmse_rad"]) for r in fixed]))
    require([i for i,r in enumerate(fixed) if int(r["selected"])] == [best] == [4], "fixed gain")
    expected = {(g,m,s) for g, models in MODELS.items() for m in models
                for s in ((0,) if m.startswith("wide") else SEEDS)}
    records = csv_rows("feedback_predictions.csv")
    require(len(records) == len(expected) == 43, "panel size")
    fingerprint = sha256()
    for path in [Path(__file__), Path(__file__).with_name("score_orth.py"),
                 Path(__file__).with_name("score_matched.py"), OUT/"orth_manifest.csv",
                 OUT/"feedback_fixed.csv", OUT/"feedback_manifest.csv", OUT/"feedback_predictions.csv"]:
        fingerprint.update(path.read_bytes().replace(b"\r\n", b"\n"))
    forecasts = {}
    for r in records:
        g, m, seed = r["group"], r["model"], int(r["seed"])
        expected.remove((g,m,seed))
        name = f"{m}_{seed}.npz"
        with np.load(BASE/g/name, allow_pickle=False) as data:
            q, choice = data["qhat"], data["choice"]
        require(q.shape == (2,N,5,200) and q.dtype == np.float32 and np.isfinite(q).all(), name)
        require(choice.shape == (2,N) and choice.dtype.kind in "iu", name)
        require(digest(q,"<f4") == r["qhat_sha_f32"] and
                digest(choice,"<i8") == r["choice_sha_i64"], "prediction digest")
        require(np.all(q[...,0] == q[...,0:1,0]), "pending first command")
        require(np.array_equal(rms(q.astype(float)-ref[None,:,None,:]).argmin(-1), choice), "choice")
        with np.load(DATA/g/name, allow_pickle=False) as old:
            first = old["qhat"][:,:,0]
            cut = old["estimate"][:,:,0]
            if "z" in old:
                z = old["z"]
            else:
                with np.load(BASE/"latent"/g/name, allow_pickle=False) as src:
                    z = src["z"]
        require(digest(z,"<f4") == r["z_sha_f32"] and np.array_equal(first,q[:,:,1]), "zero gain")
        state = np.concatenate((np.broadcast_to(cut[:,:,None,None], (2,N,5,1)), q[...,16:187:17]), -1)
        reference = ref.astype("f")[None,:,None,::17]
        u = reference+np.array(GAINS,"f")[None,None,:,None]*(reference-state)
        require(digest(u[...,np.arange(200)//17],"<f4") == r["commands_sha_f32"], "feedback clock")
        forecasts[g,m,seed] = q, choice
    require(not expected, "missing model")
    return fingerprint.hexdigest(), names, idx, ref, rows, forecasts


def labels(rows, ref):
    raw = loadmat(DATA/"feedback_confirm.mat", variable_names=["q","plan"])
    for key, dtype in (("q","<f4"),("plan","<f8")):
        arr = raw[key].transpose(1,2,0)
        require(arr.shape == (N,5,200) and np.isfinite(arr).all(), key+" invalid outcome")
        require(all(digest(arr[i],dtype) == row[key+"_sha256"] for i,row in enumerate(rows)), key+" digest")
    require(np.array_equal(arr[:,1],ref[:,np.arange(200)//17*17]), "reference hold")
    q = raw["q"].transpose(1,2,0).astype(float)
    require(np.all(q[:,:,0] == q[:,:1,0]), "first physical step")
    return q


def score(names, idx, ref, rows, forecasts):
    y = labels(rows,ref)
    cost = 1000*rms(y-ref[:,None,:])
    optimum = cost.min(1)
    runs, summary, gains, parents, effects = [], [], [], [], []
    draws = np.random.default_rng(1102).integers(48,size=(2000,48))
    comparisons = [(g,"both",g,m) for g,methods in MODELS.items() for m in methods if m!="both"]
    comparisons += [("pred",m,"pred","old") for m in ("orth","decision")]
    comparisons += [("active",m,"pred",m) for m in MODELS["active"] if m in MODELS["pred"]]
    for v,view in enumerate(VIEWS):
        values = {}
        for (g,m,seed), (q,choice) in forecasts.items():
            pred = q[v].astype(float)
            selected = choice[v]
            actual = cost[np.arange(N),selected]
            error = 1000*rms(pred-y)
            delta = 1000*rms(pred-ref[:,None,:])-cost
            metrics = dict(regret=actual-optimum, tracking=actual, oracle=optimum,
                           fixed075=cost[:,4], zero=cost[:,1],
                           benefit075=cost[:,4]-actual, benefit0=cost[:,1]-actual,
                           worse075=(actual>cost[:,4]+1e-7), worse0=(actual>cost[:,1]+1e-7),
                           q_all=error.mean(1), cost_mae=abs(delta).mean(1),
                           chosen_q=error[np.arange(N),selected])
            values.setdefault((g,m), []).append((seed,metrics,selected,error,delta))
        for subset, columns in GROUPS.items():
            ix = idx[:,list(columns)].reshape(48,-1)
            base = dict(view=view, subset=subset, parents=48, histories=ix.size)
            paired = {}
            for (g,m), entries in values.items():
                key = dict(**base, group=g, model=m)
                samples = []
                for seed, metrics, selected, error, delta in entries:
                    result = {k: a[ix].mean() for k,a in metrics.items()}
                    result.update(worst_regret=metrics["regret"][ix].max(),
                                  worst_tracking=metrics["tracking"][ix].max(),
                                  p95_regret=np.quantile(metrics["regret"][ix],.95,method="inverted_cdf"))
                    samples.append(result)
                    runs.append(dict(**key, seed=seed, **result))
                mean = {k:np.mean([s[k] for s in samples]) for k in samples[0]}
                summary.append(dict(**key, seeds=len(entries), invalid=0, feasibility="unassessed",
                                    **mean, worst_any_seed=max(s["worst_regret"] for s in samples)))
                by_parent = {k:np.mean([e[1][k][ix].mean(1) for e in entries],axis=0)
                             for k in entries[0][1]}
                paired[g,m] = by_parent
                if subset in ("novel","seen","all"):
                    for i,parent in enumerate(names):
                        parents.append(dict(**key,parent_id=parent,**{k:a[i] for k,a in by_parent.items()}))
                for b,k in enumerate(GAINS):
                    actual = cost[ix,b]
                    pick = np.mean([(e[2][ix]==b).mean() for e in entries])
                    err = np.array([e[3][ix,b] for e in entries])
                    gap = np.array([e[4][ix,b] for e in entries])
                    gains.append(dict(**key,k=k,actual=actual.mean(),predicted=actual.mean()+gap.mean(),
                                      regret=(actual-optimum[ix]).mean(),benefit0=(cost[ix,1]-actual).mean(),
                                      benefit075=(cost[ix,4]-actual).mean(),q_rmse=err.mean(),
                                      cost_mae=abs(gap).mean(),worst_cost_error=abs(gap).max(),pick_rate=pick))
            if subset in ("novel","seen","all"):
                for g,a,h,b in comparisons:
                    for metric in ("regret","tracking","q_all","cost_mae","worse075","worse0"):
                        change = paired[g,a][metric]-paired[h,b][metric]
                        lo,hi = np.quantile(change[draws].mean(1), [.025,.975])
                        effects.append(dict(**base,left=g+"_"+a,right=h+"_"+b,metric=metric,
                                            difference=change.mean(),lo=lo,hi=hi,
                                            wins=int((change < -1e-7).sum())))
    for suffix, data in [("",summary),("_runs",runs),("_gains",gains),("_parents",parents),
                         ("_effects",effects)]:
        write(suffix,data)
        print("fb_score"+suffix, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs",action="store_true")
    mode.add_argument("--score",action="store_true")
    parser.add_argument("--expect")
    args = parser.parse_args()
    if args.score:
        require(STAMP.is_file() and args.expect == STAMP.read_text().strip(), "run --check-inputs first")
    value, *items = preflight()
    print("PANEL",value,flush=True)
    if args.check_inputs:
        STAMP.write_text(value+"\n")
    else:
        require(value == args.expect, "panel or protocol changed")
        score(*items)
