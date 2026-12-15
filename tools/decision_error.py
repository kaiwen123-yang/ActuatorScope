"""AS-011OD. Post-score decomposition on the 48 novel-family parents."""
import csv

import numpy as np

import score_feedback as fb
import score_orth as op
from score_matched import OUT, VIEWS, csv_rows, require, rms


def main():
    rows, _, idx, ref, stop = op.inputs()
    key, *context = fb.preflight()
    require(key == fb.STAMP.read_text().strip(), "locked panel differs")
    ix = idx[:, op.GROUPS["novel"]].ravel()
    require(len(ix) == 768 and len(set(ix)) == 768, "unbalanced novel group")
    out = []
    for count in (9, 5):
        if count == 9:
            y = op.labels(rows, stop)[0][ix].astype(float)
        else:
            y = fb.labels(context[3], ref)[ix]
        cost = 1000*rms(y-ref[ix, None, :])
        a, b = np.triu_indices(count, 1)
        true_diff = cost[:, a]-cost[:, b]
        for group, file in (("pred", "orth_score.csv"), ("active", "active_score.csv")):
            table = csv_rows(file if count == 9 else "fb_score.csv")
            for row in table:
                if count == 9 and row["group"] != "novel":
                    continue
                if count == 5 and (row["subset"] != "novel" or row["group"] != group):
                    continue
                model = row["model"]
                v = VIEWS.index(row["view"])
                seeds = (0,) if int(row["seeds"]) == 1 else fb.SEEDS
                predictions, curves = [], []
                for seed in seeds:
                    if count == 5:
                        q, choice = context[4][group, model, seed]
                        p, chosen = q[v, ix].astype(float), choice[v, ix]
                    else:
                        with np.load(op.DATA / group / f"{model}_{seed}.npz") as d:
                            p, chosen = d["qhat"][v, ix].astype(float), d["choice"][v, ix]
                    pred = 1000*rms(p-ref[ix, None, :])
                    np.testing.assert_array_equal(pred.argmin(-1), chosen)
                    predictions.append(pred)
                    curves.append(1000*rms(p-y).mean())
                pred = np.stack(predictions)
                delta = pred-cost
                common = delta.mean(-1, keepdims=True)
                center = delta-common
                corrected = pred-common
                np.testing.assert_array_equal(np.argsort(pred, axis=-1, kind="stable"),
                                              np.argsort(corrected, axis=-1, kind="stable"))
                mse = lambda x: float(np.mean(x*x))
                require(abs(mse(delta)-mse(center)-mse(common)) < 1e-10, "orthogonality")
                diff = pred[..., a]-pred[..., b]
                flips = (diff*true_diff < 0)
                chosen = pred.argmin(-1)
                regret = cost[np.arange(len(ix)), chosen]-cost.min(-1)
                require(abs(regret.mean()-float(row["regret"])) < 1e-8, "published regret")
                require(abs(np.mean(curves)-float(row["q_all"])) < 1e-8, "published trajectory RMSE")
                out.append(dict(plans=count, group=group, model=model, view=row["view"],
                                parents=48, histories=len(ix), seeds=len(seeds), decisions=chosen.size,
                                q_all_mrad=np.mean(curves), total_mse=mse(delta),
                                common_mse=mse(common), centered_mse=mse(center),
                                common_fraction=mse(common)/mse(delta), centered_rms_mrad=np.sqrt(mse(center)),
                                pairs=flips.size, flips=flips.sum(), flip_rate=flips.mean(),
                                ties=((diff==0)|(true_diff==0)).sum(),
                                misses=(chosen!=cost.argmin(-1)).sum(), regret_mrad=regret.mean(),
                                rankings_changed_after_centering=0))
    require(len(out) == 74, "incomplete panel")
    with (OUT/"decision_error.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print("Rows, decisions, pairwise comparisons:", len(out), sum(r["decisions"] for r in out),
          sum(r["pairs"] for r in out))


if __name__ == "__main__":
    main()
