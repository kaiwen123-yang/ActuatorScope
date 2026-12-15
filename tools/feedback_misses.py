"""AS-011OV. Post-score attribution by hindsight-optimal gain on the locked panel."""
import csv
from collections import defaultdict

import numpy as np

from score_feedback import GAINS, GROUPS, OUT, STAMP, VIEWS, labels, preflight, require


def main():
    fingerprint, _, index, ref, rows, forecasts = preflight()
    require(fingerprint == STAMP.read_text().strip(), "feedback panel changed")
    scores = list(csv.DictReader((OUT / "fb_score.csv").open(encoding="utf-8")))
    costs = 1000*np.linalg.norm(labels(rows, ref)-ref[:, None], axis=2)/np.sqrt(200)
    regret = costs - costs.min(1, keepdims=True)
    best = costs.argmin(1)
    choices = defaultdict(list)
    for (group, model, _), (_, choice) in forecasts.items():
        choices[group, model].append(choice)
    result = []
    for score in scores:
        subset = score["subset"]
        if subset not in ("all", "novel", "seen"):
            continue
        ix = index[:, GROUPS[subset]].ravel()
        v, g, m = score["view"], score["group"], score["model"]
        pick = np.stack(choices[g, m])[:, VIEWS.index(v), ix]
        loss = regret[ix, pick]
        require(abs(loss.mean()-float(score["regret"])) < 1e-10, "regret mismatch")
        for j, gain in enumerate(GAINS):
            mask = best[ix] == j
            if not mask.any():
                continue
            chosen = pick[:, mask]
            wrong = chosen != j
            gap = loss[:, mask]
            result.append(dict(subset=subset, view=v, group=g, model=m, oracle_gain=gain,
                               histories=len(ix), oracle_count=int(mask.sum()), seeds=len(pick),
                               decisions=chosen.size, misses=int(wrong.sum()),
                               adjacent=int((abs(chosen-j)==1).sum()),
                               mean_loss_if_wrong_mrad=gap[wrong].mean() if wrong.any() else "",
                               contribution_mrad=gap.sum()/pick.size,
                               fixed075_contribution_mrad=regret[ix[mask], 4].sum()/len(ix),
                               **{f"picked_{k}": int((chosen == k).sum()) for k in range(5)}))
    with (OUT / "feedback_misses.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(len(result), "rows, all regrets matched")


if __name__ == "__main__":
    main()
