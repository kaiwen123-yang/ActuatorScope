"""AS-P08XF. Freeze pre-action and updated predictions without loading X08 labels."""
import argparse
from functools import partial
from itertools import product
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

from p08_predict import CUT, LATE, DATA, OUT, checked, records, csv_bytes, digest

GROUPS = ("x_low", "x_high", "x_out")
LOCK = OUT/"p08_composition_lock.csv"


def banks(base):
    dense = [[k, 2.835, 0] for k in (22, 26, 30, 34)]
    dense += [[28, t, 0] for t in (2.2, 2.55, 2.7)]
    crossed = list(product((28, 24, 32), (2.835, 2.4), (0, 1)))
    # All three share the first five laws, with the same deterministic tie-break.
    additional = [m for m in crossed if not np.all(base == np.array(m, "f"), axis=1).any()]
    choices = np.array([*base, *dense, *additional], np.float32)
    assert choices.shape == (19, 3) and len(np.unique(choices, axis=0)) == 19
    maps = dict(old=range(5), dense=range(12), cross=[*range(5), *range(12, 19)])
    assert {tuple(x) for x in choices[maps["cross"]]} == {tuple(x) for x in np.array(crossed, "f")}
    return choices, {name: np.array([19*d+j for d in range(3) for j in js])
                     for name, js in maps.items()}


def receipt(values):
    rows = []
    for k, x in sorted(values.items()):
        assert x.shape[0] == 384 and np.isfinite(x).all()
        rows.append(dict(array=k, shape="x".join(map(str, x.shape)), dtype=x.dtype.str,
                         sha256=digest(x)))
    return csv_bytes(rows)


def frozen():
    with np.load(DATA/"x_prediction.npz") as f:
        saved = dict(f)
    if LOCK.read_bytes().replace(b"\r\n", b"\n") != receipt(saved):
        raise ValueError("prediction lock or content changed")
    print("X08 outputs", len(saved), sha256(receipt(saved)).hexdigest())
    return saved


def freeze(write):
    import jax
    import p08_world as wm
    import p07_gray as gray
    assert jax.default_backend() == "cpu" and not jax.config.jax_enable_x64
    modes, panel = banks(wm.MODES)
    init = jax.jit(jax.vmap(partial(wm.start, modes=modes)))
    update = jax.jit(jax.vmap(partial(wm.correct, modes=modes)))
    propagate = jax.jit(jax.vmap(partial(wm.rollout, modes=modes)))
    original = jax.jit(jax.vmap(wm.dyn.forecast))
    rows = records(OUT/"p08_combinations.csv")
    src = loadmat(DATA/"x_inputs.mat")
    h = checked(src["past"], rows, "past")[:, :6, -120:].transpose(0, 2, 1)
    p = checked(src["plans"], rows, "plans")
    assert h.shape == (384, 120, 6) and p.shape == (384, 5, 200)
    np.testing.assert_array_equal(p[:, LATE, :102], np.repeat(p[:, :1, :102], 3, axis=1))
    buf, anchors = {}, []

    def add(key, val):
        buf.setdefault(key, []).append(np.asarray(val))

    def plans(tag, obs, commands, result):
        z, score, x = result
        y = np.asarray(propagate(obs, z, x, commands))
        n, _, _, b, t = y.shape
        stop = 102 if tag == "first" else 102-CUT
        cols = LATE if b == 5 else [0, 1, 2]
        for j, delay in enumerate(wm.DELAYS):
            panel_y = y[:, j][:, :, cols, :stop+delay]
            np.testing.assert_array_equal(panel_y, np.repeat(panel_y[:, :, :1], 3, axis=2))
        score = np.asarray(score).reshape(n, -1)
        y = y.reshape(n, -1, b, t)
        for bank, ix in panel.items():
            selected = ix[score[:, ix].argmin(1)]
            agg = wm.summarize(y[:, ix], score[:, ix])
            add(f"{tag}_{bank}_point", y[np.arange(n), selected])
            add(f"{tag}_{bank}_weighted", agg["q"].astype("f"))
            add(f"{tag}_{bank}_uniform", y[:, ix].mean(1, dtype=float).astype("f"))
            add(f"{tag}_{bank}_pick", selected)
            if bank == "old" and tag == "first":
                add("spread", 1000*agg["action_spread"])

    for pos in range(0, len(h), 64):
        sl = slice(pos, pos+64)
        state = init(h[sl])
        anchors.append(state[0])
        plans("first", h[sl], p[sl], state)
        z = gray._update(gray._initial(h[sl]), h[sl], np.zeros((64, 6), dtype="f"))
        add("first_wide2", original(z, h[sl], p[sl])[0])
    initial_hash = receipt({k: np.concatenate(v) for k, v in buf.items()})
    print("initial predictions locked", sha256(initial_hash).hexdigest(), flush=True)
    data = loadmat(DATA/"x_received.mat", variable_names=["future"])
    logged = checked(data["future"], rows, "future")[:, :6, :CUT].transpose(0, 2, 1).copy()
    np.testing.assert_array_equal(logged[:, :, 0], p[:, 0, :CUT])
    more = np.concatenate([h, logged], axis=1)
    for i, anchor in enumerate(anchors):
        sl = slice(64*i, 64*(i+1))
        plans("updated", more[sl], p[sl][:, LATE, CUT:], update(more[sl], anchor))
    values = {k: np.concatenate(v) for k, v in buf.items()}
    assert initial_hash == receipt({k: v for k, v in values.items() if not k.startswith("updated_")})
    path = DATA/"x_prediction.npz"
    if not path.exists():
        np.savez(path, **values)
    if write and not LOCK.exists():
        LOCK.write_bytes(receipt(values))
    assert receipt(values) == receipt(frozen())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.write)
    else:
        frozen()
