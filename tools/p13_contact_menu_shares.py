"""Export exact per-parent A1 counts from the fixed menu, without publishing trajectories."""
import json
import numpy as np

from p13_contact_menu_score import FREEZE, load, signature, save


if __name__ == "__main__":
    limits = json.loads(FREEZE.read_text())["AA95_mrad"]
    rows = []
    code = signature()
    for fold in ("dev", "repeat"):
        values = load(fold, code)
        for i in range(0, len(values["pid"]), 4):
            pid = int(values["pid"][i])
            task = 1+pid % 4
            costs = values["J"][i:i+4].reshape(8, 7)
            threshold = limits[f"free_native_{task}"]
            eligible = costs <= costs.min(1, keepdims=True)+threshold
            # 420 is divisible by every tie count in a seven-action menu.
            counts = np.bincount(costs.argmin(1), minlength=7)
            weighted = (eligible*(420//eligible.sum(axis=1, keepdims=True))).sum(0)
            rows.append(dict(fold=fold, parent=pid, task=task,
                             **{f"strict_{j}": x for j, x in enumerate(counts)},
                             **{f"tolerance420_{j}": x for j, x in enumerate(weighted)}))
    print(len(rows), "parent rows", save("menu_shares", rows))
