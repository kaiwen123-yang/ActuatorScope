"""Load only final P13N checkpoints after verifying the training and input receipts."""
from functools import lru_cache
import json
import torch
from p13_train import RUN, STEPS, SEEDS, fingerprint, digest, KINDS, TrustFork


@lru_cache(None)
def current_signature():
    return fingerprint()


def restore(kind, seed, device="cpu"):
    assert kind in KINDS and seed in SEEDS
    folder = RUN/f"{kind}_{seed}"
    meta = json.loads((folder/"train.done").read_text())
    cfg = meta["config"]
    assert meta["exit"]==0 and cfg["signature"]==current_signature()
    assert cfg["kind"]==kind and cfg["seed"]==seed and cfg["steps"]==STEPS
    for key in ("last.pt","curve.json","valid.npz"):
        assert meta["hashes"][key]==digest(folder/key)
    trained = torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
    assert trained["config"]==cfg and trained["step"]==STEPS
    assert {int(v["step"]) for v in trained["opt"]["state"].values()}=={STEPS}
    model = TrustFork(kind)
    model.load_state_dict(trained["model"])
    return model.to(device).eval(),meta,trained["curve"]
