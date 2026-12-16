"""Causality, stream consistency and released-prefix tests for AS-P11R."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolling import (M, STEP, SCALE, WORK, Plant, initial, append, branches, neural, split, load,
                     load_model)
from pipeline import early_fit, N, CANDIDATES
from p11_physics import history


def test(train, steps):
    torch.set_num_threads(1)
    net, _ = load_model(train / f"fork_5101_{steps}")
    d = {k: v[:32] for k, v in load("validation").items()}
    rx, plan, gains = d["rx"], d["plan"], d["gain"]
    p5, obs = initial(rx)
    y, events, B = branches(obs["state"], p5, plan, gains)
    # At t=0 an independent vectorized implementation must reproduce the
    # previously frozen tapes. No future telemetry or tracking labels here.
    with np.load(WORK/"validation_physics.npz", allow_pickle=False) as data:
        check = dict(base=y, events=events, B=B, A=obs["A"], state=obs["state"][:, :, 0],
                     score=obs["prior"], innovation=obs["innovation"])
        for key, value in check.items():
            np.testing.assert_array_equal(value.astype("f"), data[key][:len(rx), :M], err_msg=key)

    # Early estimation cannot see the last 17 slots or their residuals.
    first = rx[:1].copy()
    residuals = history(np.repeat(first, len(CANDIDATES), 0), CANDIDATES)[2]
    p, x = early_fit(first, residuals)
    first[:, N:] = np.nan
    residuals[:, N:] = np.nan
    alt, alt_x = early_fit(first, residuals)
    np.testing.assert_array_equal(p, alt)
    np.testing.assert_array_equal(x, alt_x)

    unchanged = obs["prior"].copy()
    rows = np.arange(len(rx))
    predicted = neural(net, obs, rows, y, events, B, 0, False, unchanged)
    plants = [Plant(0, len(rx)), Plant(0, len(rx))]
    plants[1].noise[:, STEP:] += 100.
    caches = [obs, obs]
    for t in (0, STEP):
        for j, plant in enumerate(plants):
            packet, _ = plant.step(rows, rows, t, plan[:, 0, t:t+STEP], gains[:, 0],
                                   caches[j]["rx"][:, -1])
            caches[j] = append(caches[j], p5, rows, packet, gains[:, 0], t)
        for key in ("state", "A", "sensors"):
            np.testing.assert_allclose(caches[0][key], caches[1][key], atol=1.e-9, rtol=1.e-9)
        if t == 0:
            for key in caches[0]:
                np.testing.assert_array_equal(caches[0][key], caches[1][key])
    assert np.any(caches[0]["innovation"] != caches[1]["innovation"])
    # Both controls have executed the same prefix. Hold the future branch
    # inputs fixed, perturb received evidence and verify the blind path.
    visible, blind = [
        [neural(net, c, rows, y, events, B, 2*STEP, hide, unchanged) for c in caches]
        for hide in (False, True)]
    np.testing.assert_array_equal(blind[0], blind[1])
    assert np.max(np.abs(visible[0]-visible[1])) > 1.e-9
    np.testing.assert_array_equal(predicted, neural(net, obs, rows, y, events, B, 0, False, unchanged))

    # Prefix sharing keys on owner, issued target and gain together.
    owners = np.repeat(rows[:, None], 7, axis=1)
    proposals = np.tile(np.arange(7), (len(rx), 1))
    group, old, row, act = split(owners, proposals, plan[:, :, :STEP], gains)
    np.testing.assert_array_equal(old[group], owners)
    np.testing.assert_array_equal(plan[row, act, 0][group], plan[:, :, 0])
    np.testing.assert_array_equal(gains[row, act][group], gains)
    print("PASS 32 histories: tapes, early cutoff, post-action masking, prefix sharing.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, default=WORK.parent/"train")
    cli.add_argument("--steps", type=int, default=20000)
    args = cli.parse_args()
    test(args.train, args.steps)
