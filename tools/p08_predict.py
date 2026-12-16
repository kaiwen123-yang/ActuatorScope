"""AS-P08W. Freeze the two cuts before reading any position labels."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT / "results", ROOT / "local/p08"
LEDGER = OUT / "p08_forecasts.csv"
VIEWS = ("nominal", "rx", "coarse", "coarse_rx")
LATE = [0, 3, 4]
CUT = 85


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_bytes(rows):
    import io
    f = io.StringIO(newline="")
    wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    return f.getvalue().encode()


def checked(a, rows, key):
    if a.shape[-1] != len(rows) or a.dtype != np.float32:
        raise ValueError(key)
    for i, row in enumerate(rows):
        if digest(a[..., i].T) != row[key+"_sha256"]:
            raise ValueError(f"{key} digest mismatch {i}")
    return a.T.copy()


def load_inputs():
    batches = []
    for prefix, name in (("", "source"), ("challenge_", "challenge")):
        rows = records(OUT/f"p08_{name}.csv")
        x = loadmat(DATA/f"{prefix}inputs.mat")
        h = checked(x["past"], rows, "past")[:, :6, -120:].transpose(0, 2, 1)
        p = checked(x["plans"], rows, "plans")
        r = checked(x["ref"], rows, "reference")
        batches.append((h, p, r))
    return [np.concatenate(col) for col in zip(*batches)]


def executed_prefix(commands):
    pieces = []
    for prefix, name in (("", "source"), ("challenge_", "challenge")):
        rows = records(OUT/f"p08_{name}.csv")
        y = loadmat(DATA/f"{prefix}received.mat", variable_names=["future"])["future"]
        data = checked(y, rows, "future")[:, :6, :CUT].transpose(0, 2, 1).copy()
        y[CUT:] = np.nan
        np.testing.assert_array_equal(y[:CUT, :6].transpose(2, 0, 1), data)
        pieces.append(data)
    prefix = np.concatenate(pieces)
    for plan in LATE:
        np.testing.assert_array_equal(prefix[:, :, 0], commands[:, plan, :CUT])
    return prefix


def degrade(h, view):
    a = h.copy()
    if "coarse" in view:
        unit = np.deg2rad(.1)
        a[:, :, 1] = np.rint(a[:, :, 1]/unit)*unit
    if "rx" in view:
        # Assume a constant age of one tick and treat each slot as a new report.
        a[:, :, 3:5] = [.001, 0.]
    if view != "nominal":
        for r in a:
            new = np.flatnonzero(r[:, 4] == 0)
            t = new - np.rint(1000*r[new, 3])
            if np.any(np.diff(t) <= 0):
                raise ValueError("non-increasing fresh packet times")
            v = np.r_[0., 1000*np.diff(r[new, 1])/np.diff(t)]
            r[:, 2] = v[np.maximum(0, np.cumsum(r[:, 4] == 0)-1)]
    return a


def freeze():
    import jax
    import p07_gray as gray
    import p08_world as world
    if jax.default_backend() != "cpu" or jax.config.jax_enable_x64:
        raise RuntimeError("use JAX CPU float32")
    h, p, _ = load_inputs()
    assert h.shape == (896, 120, 6) and p.shape == (896, 5, 200)
    lock = []
    exact = jax.jit(jax.vmap(world.dyn.forecast))

    def store(name, batches):
        data = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
        file = DATA/f"{name}_prediction.npz"
        stamp = sha256()
        for key in sorted(data):
            a = np.asarray(data[key])
            if not np.isfinite(a).all():
                raise ValueError(key)
            stamp.update((key+str(a.shape)+a.dtype.str+digest(a)).encode())
        if file.exists():
            with np.load(file) as existing:
                for key in data:
                    np.testing.assert_array_equal(data[key], existing[key])
        else:
            np.savez(file, **data)
        lock.append(dict(view=name, histories=len(h), plans=data["q"].shape[-2],
                         horizon=data["q"].shape[-1], content_sha256=stamp.hexdigest()))
        print(lock[-1], flush=True)

    cached = []
    for view in VIEWS:
        batches, diff = [], []
        for k in range(0, len(h), 128):
            obs = degrade(h[k:k+128], view)
            plans = p[k:k+128]
            b = world.observe(obs)
            bank = world.imagine(b, plans)
            s = b.score.reshape(128, -1)
            z = gray._update(gray._initial(obs), obs, np.zeros((128, 6), dtype="f"))
            wide = np.asarray(exact(z, obs, plans)[0])
            diff.append(np.max(abs(bank[:, 0]-wide)))
            if view == "nominal":
                cached.append(b)
                for j, delay in enumerate(world.DELAYS):
                    same = bank[:, 5*j:5*j+5, LATE, :102+delay]
                    np.testing.assert_array_equal(same, np.repeat(same[:, :, :1], 3, axis=2))
                if not k:
                    # Permuting candidate commands cannot change the estimates or predictions.
                    np.testing.assert_array_equal(world.imagine(b, plans[:, ::-1])[:, :, ::-1], bank)
                    np.testing.assert_array_equal(degrade(obs, "nominal"), obs)
                batches.append(dict(q=bank, score=s, wide=wide, last=obs[:, -1, 1]))
            else:
                agg = world.summarize(bank, s)
                batches.append(dict(q=agg["q"].astype("f"), wide=wide))
        print(view, "maximum nominal-law reimplementation difference rad", max(diff))
        if max(diff) > 5e-4:
            raise ArithmeticError("investigate bank vs two-step observer")
        store(view, batches)

    # Only after static decisions are fixed can a rolling predictor use this prefix.
    prefix = executed_prefix(p)
    for name in ("extra_step", "received"):
        batches = []
        for i, old in enumerate(cached):
            sl = slice(i*128, (i+1)*128)
            new = prefix[sl] if name == "received" else prefix[sl, :0]
            b = world.observe(new, old)
            plans = p[sl][:, LATE]
            y = world.imagine(b, plans[:, :, CUT:] if name == "received" else plans)
            if name == "extra_step":
                y = y[..., CUT:]
            np.testing.assert_array_equal(y[..., :18], np.repeat(y[:, :, :1, :18], 3, axis=2))
            batches.append(dict(q=y, score=b.score.reshape(128, -1)))
        store(name, batches)
    data = csv_bytes(lock)
    if "--write" in sys.argv and not LEDGER.exists():
        LEDGER.write_bytes(data)
    if LEDGER.read_bytes().replace(b"\r\n", b"\n") != data:
        raise ValueError("prediction manifest changed")


if __name__ == "__main__":
    freeze()
