"""AS-P09. Simulation-only, single-state substitutions at the P08N cut.

The altered trajectory keeps every other true plant state, plant configuration
and future command. This is an oracle sensitivity test, not a deployed observer.
No original P08 sensor packets or fitted predictions are reconstructed.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import OUT, prepare, plant, require, digest

DEST = OUT / "p09_inner.csv"


def rms_mrad(y):
    return 1000*np.sqrt(np.mean(y**2, axis=0))


def study():
    rows, _, strong, cmd, ref, ratio, hz, limit = prepare("repeat", 881221)
    q, raw, _, cut = plant(cmd, ratio, hz, limit)
    require(all(digest(q[:, i]) == row["q_sha256"] for i, row in enumerate(rows)), "source")
    q = q.astype(float)
    true_cost = rms_mrad(q-ref[:, :, None])
    result = []
    for mode in ("inner", "inner_vi", "inner_rx"):
        alt, pre, _, x = plant(cmd, ratio, hz, limit, reset=mode)
        require(np.array_equal(raw[:600], pre[:600]), "changed prehistory")
        require(np.array_equal(cut[:9], x[:9]), "other states changed")
        if mode == "inner":
            require(np.all(x[9] == 0), "failed zero intervention")
        elif mode == "inner_vi":
            require(np.array_equal(x[9], .5994*cut[2]+.2975*cut[0]), "instantaneous estimate")
        diff = alt.astype(float)-q
        base = rms_mrad(diff[:, :, 0])
        action = rms_mrad(diff[:, :, 1:]-diff[:, :, :1]).mean(1)
        selected = rms_mrad(alt.astype(float)-ref[:, :, None]).argmin(1)
        flip = selected != true_cost.argmin(1)
        regret = true_cost[np.arange(len(q[0])), selected] - true_cost.min(1)
        for level in (0, 1):
            ix = strong == level
            parents = {r["parent_id"] for i, r in enumerate(rows) if ix[i]}
            result.append(dict(panel="P08N", intervention=mode, strong=level,
                               parents=len(parents), histories=int(ix.sum()),
                               inner_error_rms_V=np.sqrt(np.mean((x[9, ix]-cut[9, ix])**2)),
                               base_shift_mrad=base[ix].mean(), action_shift_mrad=action[ix].mean(),
                               action_p95_mrad=np.quantile(action[ix], .95),
                               flips=int(flip[ix].sum()), regret_mrad=regret[ix].mean(),
                               peak_regret_mrad=regret[ix].max()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = study()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    if args.write:
        DEST.write_bytes(buf.getvalue().encode("utf-8"))
    require(DEST.read_text(encoding="utf-8") == buf.getvalue(), "inner intervention changed")
    print(buf.getvalue())
