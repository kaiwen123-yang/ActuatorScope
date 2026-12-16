"""Optional after-the-fact cross-check. No model weights or network policy are used."""
import argparse
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, require
from .policy import forecasts
from .score import TABLES, read


def check(reference, tables, fresh=None):
    data, _ = read(tables)
    with np.load(reference, allow_pickle=False) as cached:
        require(cached["labels"][:2].tolist() == ["gn", "signed"], "wrong published order")
        for split in ("V", "H"):
            original = cached[split+"_pick"][:, :2]
            y = cached[split+"_actual"]
            values = data[split]["F"]
            current = np.column_stack((values["g"], values["new"]))
            i = np.arange(len(current))[:, None]
            np.testing.assert_allclose(y[i, original], y[i, current], atol=1e-9, rtol=0)
            np.testing.assert_allclose(y[i, current], np.c_[values["gn"], values["signed"]],
                                       atol=1e-9, rtol=0)
            print(split, "decision differences", (original != current).sum(0),
                  "max tracking difference", float(np.max(np.abs(y[i, original]-y[i, current]))))
            for row, model in zip(*np.nonzero(original != current)):
                a, b = original[row, model], current[row, model]
                print("id", split, 512+row//8, row%8, model, a, b, "cost", y[row, a])
                if fresh and split == "H":
                    block = fresh/f"{512+row//64*8}.npz"
                    import json
                    require(digest(block) == json.loads(block.with_suffix(".done").read_text())["output"],
                            "changed H block")
                    with np.load(block, allow_pickle=False) as x:
                        section = slice(row%64, row%64+1)
                        stats = forecasts(*(x[k][section] for k in ("base", "signed", "weight", "ref")))
                        np.testing.assert_array_equal(x["truth"][row%64, a], x["truth"][row%64, b])
                        print("forecast gap", float(stats[model][0, a]-stats[model][0, b]), "true trace identical")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="Prior GN4/signed columns of the local P13C/N evaluation")
    p.add_argument("--tables", type=Path, default=TABLES)
    p.add_argument("--fresh", type=Path)
    a = p.parse_args()
    check(a.reference, a.tables, a.fresh)
