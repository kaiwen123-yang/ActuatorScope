"""AS-009S. Freeze predictions for changed plans without requesting their responses."""
import argparse
import time
import zipfile

import jax
import jax.numpy as j
import numpy as np
from flax import serialization

import axis_train as net
import causal_kernel as ck
from axis_score import SEEDS, STRIDES, shifted_array


def main(wait):
    assert jax.default_backend() == "cpu", "Use the CPU backend for a paired replay with the original commands"
    out = ck.LOCAL / "shifted"
    out.mkdir(exist_ok=True)
    plan = shifted_array("plan")
    assert np.array_equal(plan[:, 0], ck.branches("val", "plan")[:, 0])
    deadline = time.monotonic() + wait
    variable_tree = net.Encoder().init(jax.random.key(0), j.zeros((1, 9, 7)))
    forward = jax.jit(net.rollout)

    def freeze(stem, f, ref, tol):
        assert f.shape == (2, 384, 9, 200) and np.isfinite(f).all()
        deviation = np.abs(f[:, :, 0] - ref).max()
        assert deviation <= tol, (stem, deviation, tol)
        choices = ck.rms(f.astype(float)-plan[None, :, :1]).argmin(-1)
        np.savez(out / (stem + ".npz"), qhat=f, choice=choices)
        print("Frozen", stem, "unchanged original, peak difference (rad)", deviation)

    for s in STRIDES:
        model = ck.fit(ck.histories("train", s), ck.branches("train", "plan"),
                       ck.branches("train", "q"))
        pred = np.stack([model(h, plan.astype(float)) for h in ck.histories("val", s)])
        ref = np.load(ck.LOCAL / f"causal_kernel_{s}_all.npy")[:, :, 0]
        freeze(f"kernel_{s}_0", pred, ref, 1e-10)
        hist, original = net.get_data("val", s)
        for idx, name in enumerate(net.MODES):
            for seed in SEEDS:
                stem = f"{name}_{s}_{seed}"
                src = net.CACHE / stem
                while not zipfile.is_zipfile(src.with_suffix(".npz")):
                    if time.monotonic() >= deadline:
                        raise FileNotFoundError(stem)
                    time.sleep(2)
                weights = serialization.from_bytes(variable_tree, src.with_suffix(".msgpack").read_bytes())
                f, base = [], []
                for start in range(0, len(hist), net.BATCH):
                    ix = np.arange(start, start+net.BATCH)
                    f.append(np.asarray(forward(weights, hist[ix], plan[ix % 384], j.asarray(idx))))
                    base.append(np.asarray(forward(weights, hist[ix], original[ix % 384], j.asarray(idx))))
                same = np.concatenate(base).reshape(2, 384, 9, 200)[:, :, 0]
                freeze(stem, np.concatenate(f).reshape(2, 384, 9, 200), same, 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=0)
    main(parser.parse_args().wait_seconds)
