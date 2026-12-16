"""Audit actual optimizer state and exact continuation. Local checkpoint files stay private."""
import json
import torch

from fork.model import VARIANTS
from p11_train import RUN, SEEDS, fingerprint, digest
from p11_tasks import table


def run():
    sha = fingerprint()
    rows = []
    for name in VARIANTS:
        for seed in SEEDS:
            previous = []
            previous_sha = None
            stages = ([500] if name in ("fork","transformer","static","gru") and seed==5101 else [])
            stages += [2500,20000]
            for steps in stages:
                folder = RUN/f"{name}_{seed}_{steps}"
                meta = json.loads((folder/"train.done").read_text())
                assert meta["inputs_sha"]==sha and meta["step"]==steps and meta["exit_code"]==0
                assert meta["hardware_feedback"] is False and meta["batch"]==32
                for file,expected in meta["outputs"].items():
                    assert digest(folder/file)==expected
                if previous_sha is not None:
                    line = json.loads((folder/"prefix.json").read_text())
                    assert line["previous"]==previous_sha and line["new"]==meta["config_sha"]
                end = torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
                best = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
                assert end["config"]==best["config"]==meta["config_sha"]
                assert end["step"]==steps and best["step"]==meta["best_step"]
                assert previous==end["history"][:len(previous)]
                previous = end["history"]
                previous_sha = meta["config_sha"]
                slots = end["optimizer"]["state"]
                assert {int(x["step"]) for x in slots.values()}=={steps}
                for x in slots.values():
                    assert torch.isfinite(x["exp_avg"]).all() and torch.isfinite(x["exp_avg_sq"]).all()
                for ckpt in (best,end):
                    assert all(torch.isfinite(z).all() for z in ckpt["model"].values())
            rows.append(dict(model=name,seed=seed,updates=steps,optimizer_step=steps,
                 parameter_count=meta["parameters"],optimizer_elements=sum(x["exp_avg"].numel() for x in slots.values()),
                 stages="|".join(map(str,stages)),best_step=meta["best_step"],
                 best_objective=end["best"],last_objective=previous[-1]["validation_mrad"]+
                 1.5*previous[-1]["delta_mrad"],best_sha=meta["outputs"]["best.pt"],
                 last_sha=meta["outputs"]["last.pt"],grad_peak=max(x["gradient"] for x in previous)))
    assert len(rows)==75 and sum(r["updates"] for r in rows)==1500000
    table("training_audit",rows)
    print("verified all 75 optimizer step counts, moments, weights, signatures and interim curves")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    run()
