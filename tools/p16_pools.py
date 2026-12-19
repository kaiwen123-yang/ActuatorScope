"""Replay only the two already opened P15 depth panels. No training or device control."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p15_tables import OUT, hash_file

CONDITIONS = ("pool7", "pool14", "pool28", "pool49", "additive",
              "true_interaction", "aligned_true_interaction", "true_row", "true_column",
              "true_mains")
SIZES = ("1440k", "14400k")
KINDS = ("fork", "plain", "gru")
SEEDS = (5101, 5102, 5103)
NAMES = ["gn4", "signed"] + [f"eight_{s}_{k}_{i}" for s in SIZES for k in KINDS for i in SEEDS]
PANELS = {"repeat": (15121906, 256), "shift": (15121907, 128)}


def components(y):
    assert y.shape[1:] == (49,) and np.isfinite(y).all()
    x = y.reshape(-1, 7, 7).astype(np.float64)
    mu = x.mean((1, 2), keepdims=True)
    row = x.mean(2, keepdims=True)-mu
    col = x.mean(1, keepdims=True)-mu
    inter = x - (mu+row+col)
    for axis in (1, 2):
        np.testing.assert_allclose(inter.mean(axis), 0, atol=1e-8)
    return mu, row, col, inter


def pool(k):
    a, b = divmod(np.arange(49), 7)
    return np.flatnonzero((b-a) % 7 < k)


def decompose(price, actual):
    # First four selections never see simulator outcomes. Preserve row-major tie order.
    choices = []
    for k in (1, 2, 4, 7):
        ids = pool(k)
        choices.append(ids[price[:, ids].argmin(1)])
    m, a, b, inter = components(price)
    t, u, v, exact = components(actual)
    scale = (actual.std(1) / price.std(1).clip(1e-10))[:, None, None]
    for hybrid in (m+a+b, m+a+b+exact, (m+a+b)*scale+exact,
                   m+u+b+inter, m+a+v+inter, t+u+v+inter):
        choices.append(hybrid.reshape(-1, 49).argmin(1))
    return np.stack(choices, axis=-1).astype(np.uint8)


def run(folder, panel, pilot):
    import torch
    import p15_exposure as exp
    import p15_eval as ev
    from fork.p15_world import WorldFork
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.08)
    src = OUT/f"p15_depth_{panel}.npz"
    lock = hash_file(OUT/"p15_depth_receipt.json")
    assert hash_file(folder/"evaluation.lock") == lock
    assert hash_file(src) == json.loads(src.with_suffix(".json").read_text())["sha"]
    with np.load(src, allow_pickle=False) as old:
        ids = [old["labels"].tolist().index(key) for key in NAMES]
        picks = old["chosen"][ids]
        actual = old["actual"]
    with patch.object(exp, "FOLDER", folder), exp.active() as cfg:
        assert cfg["panels"][panel] == list(PANELS[panel])
        if pilot:
            from itertools import islice
            read = ev.read
            with patch.object(ev, "read", lambda split: islice(read(split), 1)):
                blocks = ev.materialize(panel)
        else:
            blocks = ev.materialize(panel)
    y = torch.cat([b[-1] for b in blocks]).cpu().numpy()
    np.testing.assert_array_equal(y, actual[:len(y)])
    top, meta = [], {}
    with torch.inference_mode():
        for idx, key in enumerate(NAMES):
            net = key
            if idx >= 2:
                _, size, kind, seed = key.split("_")
                name = f"{size}_{kind}_{seed}"
                path = folder/"models"/name/"last.pt"
                assert hash_file(path) == cfg["models"][name]["checkpoint"]
                state = torch.load(path, weights_only=True, map_location="cpu")
                assert state["step"] == 8192
                net = WorldFork(size, kind)
                net.load_state_dict(state["net"])
                del state
                net = net.cuda().eval()
            result = [ev.evaluate(net, b) for b in blocks]
            _, native, score = [torch.cat(t).cpu().numpy() for t in zip(*result)]
            ref = picks[idx, :len(y)]
            rows = np.arange(len(y))
            change = y[rows,native]-y[rows,ref]
            meta[key] = [int((native != ref).sum()), float(abs(change).max()),
                         int((score.argmin(1) != ref).sum())]
            print(panel, key, meta[key], flush=True)
            np.testing.assert_array_equal(native, ref)
            top.append(decompose(score, y))
            del net, result
    print("peak allocated MiB", torch.cuda.max_memory_allocated()/2**20)
    if not pilot:
        target = OUT/f"p16_pools_{panel}.npz"
        np.savez_compressed(target, choices=np.stack(top), names=NAMES, modes=CONDITIONS)
        receipt = dict(source=hash_file(src), lock=lock, digest=hash_file(target), panel=panel,
                       generator=hash_file(Path(__file__)), mismatches=meta, torch=str(torch.__version__),
                       numpy=np.__version__, seed=list(SEEDS), trained=False, hardware=False)
        target.with_suffix(".json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("depth", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.depth, args.panel, args.pilot)
