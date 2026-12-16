"""AS-P09. Retrospective virtual preload sweep on P08N parents.

Only the pre-cut preload waveform is rescaled. The future menu, target, delay,
two limits, load and current-loop frequency are untouched. No observation noise
is regenerated. Neither the on_tie model nor the learned predictors are rerun.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import OUT, prepare, plant, require

DEST = OUT / "p09_overlap.csv"


def evaluate(amplitude, rows, cmd, ref, ratio, hz, limit):
    modified = cmd.copy()
    for i, row in enumerate(rows):
        start = 600 - int(row["duration_ms"]) - int(row["common_ms"])
        q0 = cmd[0, i, 0]
        offset = cmd[start:600, i, :] - q0
        scale = amplitude / np.abs(offset).max()
        modified[start:600, i, :] = (q0 + scale * offset).astype(np.float32)
        require(abs(np.abs(modified[start:600, i, :] - q0).max() - amplitude) < 2e-8,
                "wrong preload amplitude")
    require(np.array_equal(modified[600:], cmd[600:]), "future changed")
    require(np.array_equal(modified[:, :128], modified[:, 128:]), "unpaired")
    q, raw, voltage_clip, cut = plant(modified, ratio, hz, limit)
    touched = (np.abs(raw[:600, :, 0]) > limit[:, 0]).any(0)
    high, low = touched[:128], touched[128:]
    neither = ~high & ~low
    mixed = high != low
    both = high & low
    # For neither, the plant equations never use the different limits through
    # t=599. Identical states and inputs then imply identical noiseless histories.
    require(np.array_equal(cut[:, :128][:, neither], cut[:, 128:][:, neither]),
            "different unactivated states")
    require(np.array_equal(raw[:600, :128, 0][:, neither], raw[:600, 128:, 0][:, neither]),
            "different unactivated demands")
    span = np.ptp(modified[480:600, :, 0], axis=0)
    cost = 1000 * np.sqrt(np.mean((q.astype(float) - ref[:, :, None])**2, axis=0))
    winners = cost.argmin(1)
    switched = winners[:128] != winners[128:]
    # Minimum excess tracking cost if both objects must choose the same action.
    # Only for identical histories and equal prior mass on the two limits.
    excess = cost - cost.min(axis=1, keepdims=True)
    common_loss = ((excess[:128] + excess[128:]) * .5).min(1)
    parent_ids = np.array([r["parent_id"] for r in rows[:128]])
    return dict(panel="P08N", amplitude_rad=amplitude, parents=len(set(parent_ids)),
                histories=len(rows), pairs=len(high), pre_voltage_hits=int(voltage_clip[:600].any((0, 2)).sum()),
                span_min_rad=span.min(), span_max_rad=span.max(),
                below_0p2_histories=int((span < .2).sum()),
                below_0p2_clipped_histories=int(((span < .2) & touched).sum()),
                clipped_high=int(high.sum()), clipped_low=int(low.sum()),
                neither=int(neither.sum()), mixed=int(mixed.sum()), both=int(both.sum()),
                neither_parent_count=len(set(parent_ids[neither])),
                neither_switch_pairs=int((switched & neither).sum()),
                mixed_switch_pairs=int((switched & mixed).sum()),
                both_switch_pairs=int((switched & both).sum()),
                neither_mean_min_regret_mrad=common_loss[neither].mean(),
                neither_max_min_regret_mrad=common_loss[neither].max(),
                min_margin_mrad=np.diff(np.sort(cost, axis=1), axis=1)[:, 0].min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows, _, _, cmd, ref, ratio, hz, limit = prepare("repeat", 881221)
    table = [evaluate(x, rows, cmd, ref, ratio, hz, limit) for x in (.08, .10, .12, .14, .16)]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    if args.write:
        DEST.write_bytes(buf.getvalue().encode("utf-8"))
    require(DEST.read_text(encoding="utf-8") == buf.getvalue(), "sweep changed")
    print(buf.getvalue())
