"""AS-P09. Post-hoc, simulation-only check of P08N's calibration routing rule.

Checks a post-hoc 0.2 rad rule and the midpoint of the P08H gap. P08N is
already open. No independent confirmation, new predictor or motor interface.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import OUT, prepare, load_table, require

DEST = OUT / "p09_shortcut.csv"


def command_ranges(tag, seed):
    rows, same, strong, cmd, _, _, _, _ = prepare(tag, seed)
    history = cmd[480:600, :, 0]
    require((history[:, :, None] == cmd[480:600]).all(), "plan-specific history")
    return rows, same, strong, np.ptp(history, axis=0)


def run():
    h = command_ranges("hidden", 881216)
    # Only P08H sets this threshold. Do not read the P08N labels to fit it.
    high_weak = h[3][~h[2]].max()
    low_strong = h[3][h[2]].min()
    require(high_weak < low_strong, "P08H command ranges overlap")
    methods = (("posthoc", .2), ("H_midgap", (high_weak + low_strong)/2))
    result = []
    for panel, dataset in (("P08H", h), ("P08N", command_ranges("repeat", 881221))):
        rows, same, strong, span = dataset
        for method, split in methods:
            pick_fixed = span < split
            summary = dict(panel=panel, threshold_method=method, parents=len({r["parent_id"] for r in rows}),
                           histories=len(rows), weak_max_rad=span[~strong].max(),
                           strong_min_rad=span[strong].min(), threshold_rad=split,
                           routed_to_calibration=int(pick_fixed.sum()),
                           same_as_weak=int(np.sum(pick_fixed == ~strong)),
                           same_as_match=int(np.sum(pick_fixed == np.tile(same, 2))),
                           same_as_tie="", same_as_on_tie_weight="", same_as_on_tie_error="",
                           max_abs_error_diff_mrad="", mean_error_mrad="")
            if panel == "P08N":
                records = load_table("repeat_records")
                key = lambda r: (r["parent"], r["member"], r["object"], r["rule"])
                lookup = {key(r): r for r in records}
                require(len(lookup) == len(records) == 7*len(rows), "invalid rule rows")
                def get(rule, field):
                    return np.array([float(lookup[r["parent_id"], r["member"], r["firmware"], rule][field])
                                     for r in rows])
                def route(field):
                    return np.where(pick_fixed, get("always5", field), get("history", field))
                err = route("error")
                delta = np.abs(err - get("on_tie", "error"))
                summary.update(same_as_tie=int(np.sum(pick_fixed == get("on_tie", "tie"))),
                               same_as_on_tie_weight=int(np.sum(route("low_weight") == get("on_tie", "low_weight"))),
                               same_as_on_tie_error=int(np.sum(delta == 0)),
                               max_abs_error_diff_mrad=delta.max(), mean_error_mrad=err.mean())
            result.append(summary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = run()
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    out.writeheader()
    for row in table:
        out.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()})
    if args.write:
        DEST.write_bytes(buf.getvalue().encode("utf-8"))
    require(DEST.read_text(encoding="utf-8") == buf.getvalue(), "routing comparison differs")
    print(buf.getvalue())
