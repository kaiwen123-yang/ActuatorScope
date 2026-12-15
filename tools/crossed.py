"""AS-009H. Post-hoc 2 x 2 decomposition from frozen forecasts, no fitting."""
import itertools
import numpy as np
from axis_score import cache, ci, SEEDS, STRIDES, shifted_array
from causal_kernel import branches, VIEWS, write_rows, read_rows, rms, p95


def main():
    summary, diffs = [], []
    n = 0
    for shifted in (False, True):
        count = 9 if shifted else 5
        panel = "shifted" if shifted else "axis"
        inp = shifted_array if shifted else lambda field: branches("val", field)
        ref = inp("plan")[None, :, :1].astype(float)
        controls = read_rows(panel + "_summary.csv")
        saved = {}
        for step in STRIDES:
            arrays = {}
            for m in ("paired", "kernel"):
                seeds = SEEDS if m == "paired" else [0]
                output = np.stack([cache(m, step, seed, shifted)[0] for seed in seeds])
                arrays[m] = output[:, :, :, :count].astype(float)
            for a, d in itertools.product(arrays, repeat=2):
                base = arrays[a][:, :, :, :1]
                delta = arrays[d] - arrays[d][:, :, :, :1]
                f = base + delta
                chosen = rms(f-ref).argmin(-1)
                saved[step, a, d] = f, chosen
        # No scoring label was used to construct any of these choices.
        q = inp("q")[:, :count].astype(float)
        true_cost = rms(q-ref[0])
        gaps = true_cost-true_cost.min(-1, keepdims=True)
        regret = {}
        for (step, a, d), (forecast, pick) in saved.items():
            # True errors here give a retrospective algebra check, never a certificate.
            b = forecast[:, :, :, :1]
            de = forecast-b
            x = b-ref
            ae = rms(q[:, :1]-b)
            be = rms(q-q[:, :1]-de)
            bound = 2*ae*rms(de) + 2*(rms(x+de)+ae)*be + be**2
            g0 = true_cost**2 - true_cost[:, :1]**2
            g1 = 2*(x*de).mean(-1) + rms(de)**2
            assert np.max(np.abs(g0-g1)-bound) < 1e-12
            n += g1[..., 1:].size
            for j, view in enumerate(VIEWS):
                sel = pick[:, j]
                loss = 1000*gaps[np.arange(384), sel]
                combined = 1000*rms(forecast[:, j]-q).mean(-1)
                key = (step, view, a, d)
                regret[key] = loss.mean(0)
                if a == d:
                    old = next(r for r in controls if int(r["stride_ms"]) == step
                               and r["model"] == a and r["view"] == view)
                    assert abs(loss.mean()-float(old["regret"])) < 1e-10
                summary.append(dict(panel=panel, stride_ms=step, view=view, base=a, effect=d,
                                    runs=len(sel), parents=96, plans=count,
                                    mean_plan_error=combined.mean(),
                                    regret=loss.mean(), regret_p95=np.mean([p95(z) for z in loss]),
                                    worst_regret=loss.max(), worse_than_original=(loss>1000*gaps[:, 0]+1e-7).mean()))
        for (step, view, a, d), z in regret.items():
            if a == d:
                continue
            for other in ("paired", "kernel"):
                diff = z - regret[step, view, other, other]
                lo, hi = ci(diff)
                diffs.append(dict(panel=panel, stride_ms=step, view=view, base=a, effect=d,
                                  reference=other, regret_change=diff.mean(), lo=lo, hi=hi))
        del saved
    assert n == 2*2*(3+3+3+1)*384*(4+8)
    write_rows("crossed_summary.csv", summary)
    write_rows("crossed_differences.csv", diffs)
    print(n, "non-reference squared cost gap checks")


if __name__ == "__main__":
    main()
