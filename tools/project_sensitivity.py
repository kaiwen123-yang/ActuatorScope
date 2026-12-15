"""AS-010JP. CPU-only local history sensitivities. No state or future labels."""
import csv
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import loadmat

import joint_dynamics as dyn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
N = 2304
BATCH = 128
SEEDS = (5101, 5102, 5103)
PARAMS = ("ratio", "friction", "hz")
FIELDS = ("raw", "projected", "remaining", "unique", "unique_fraction",
          "smin_before", "smin_after", "source_packets")


def require(value, message):
    if not value:
        raise ValueError(message)


def bytes32(x):
    return np.asarray(x, dtype="<f4").tobytes(order="C")


def histories():
    # Only grouping and input checksums from the public source ledger.
    with (OUT / "factorial_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        keys = ("local_column", "parent_id", "strong", "past_sha256", "stress_sha256")
        rows = [{k: row[k] for k in keys} for row in csv.DictReader(stream)]
    require([int(r["local_column"]) for r in rows] == list(range(1, N+1)), "source order")
    data = loadmat(ROOT / "local/factorial/inputs.mat", variable_names=["past", "stress"])
    inputs = []
    for key in ("past", "stress"):
        h = data[key].transpose(2, 0, 1)
        require(h.shape == (N, 200, 8), "source shape")
        for i, row in enumerate(rows):
            require(sha256(bytes32(h[i].T)).hexdigest() == row[key+"_sha256"], "input digest")
        inputs.append(h[:, -120:, :6])
    parents, order = np.unique([r["parent_id"] for r in rows], return_inverse=True)
    strong = np.array([int(r["strong"]) for r in rows], bool)
    require(len(parents) == 48 and np.all(np.bincount(order) == 48), "parent counts")
    require(all(len(np.unique(strong[order == p])) == 1 for p in range(48)), "parent stratum")
    require(strong.sum() == N//2, "unbalanced preload")
    return np.concatenate(inputs).astype("f"), parents, order, strong


def weight_jacobian(z, h):
    r = dyn.residual(z, h)
    jac = jax.jacfwd(dyn.residual)(z, h)
    # Use the same robust normal-equation weights, frozen at this z.
    w = jax.lax.rsqrt(1. + jnp.square(r/3.))
    return jac*jnp.sqrt(w[:, None]), jac.T @ (w[:, None]*jac)


@jax.jit
@jax.vmap
def reverse_check(z, h):
    r = dyn.residual(z, h)
    jac = jax.jacrev(dyn.residual)(z, h)
    return jac/(1. + (r/3.)**2)[:, None]**.25


def remove_columns(a, b):
    # Numerical Moore-Penrose inverse convention, no physical cutoff.
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    tol = np.finfo(a.dtype).eps * max(a.shape[-2:]) * s[:, :1]
    u = u*(s > tol)[:, None, :]
    return b - u @ (u.swapaxes(1, 2) @ b)


def fraction(y, x):
    return np.divide(y, x, out=np.full_like(x, np.nan), where=x != 0.)


def measures(jac, count, verify=False):
    a, b = jac[:, :, :8], jac[:, :, 8:]
    projected = remove_columns(a, b)
    before = np.linalg.norm(b, axis=1)
    after = np.linalg.norm(projected, axis=1)
    unique = np.empty_like(after)
    for k in range(3):
        nuisance = np.delete(jac, 8+k, axis=2)
        column = b[:, :, k:k+1]
        residual = remove_columns(nuisance, column)
        unique[:, k] = np.linalg.norm(residual[:, :, 0], axis=1)
        if verify:
            for i in (0, len(a)-1):
                for terms, target, reference in ((a, b, projected), (nuisance, column, residual)):
                    fit = np.linalg.lstsq(terms[i], target[i], rcond=None)[0]
                    np.testing.assert_allclose(target[i]-terms[i] @ fit, reference[i], rtol=1e-7, atol=1e-8)
    require(np.all(after <= before+1e-9) and np.all(unique <= after+1e-9), "projection increased norm")
    first = np.linalg.svd(b, compute_uv=False)[:, -1]
    last = np.linalg.svd(projected, compute_uv=False)[:, -1]
    require(np.all(last <= first+1e-9), "minimum singular value increased")
    shared = [np.broadcast_to(v[:, None], before.shape) for v in (first, last, count)]
    return np.stack([before, after, fraction(after, before), unique, fraction(unique, before), *shared], axis=2)


def evaluate(h, seed, forward):
    with np.load(ROOT / f"local/joint/refine_{seed}.npz", allow_pickle=False) as f:
        z = f["z"]
    require(z.shape == (2*N, 11) and np.isfinite(z).all() and z.dtype == np.float32, "invalid z")
    jac_hash = sha256()
    scores = []
    discrepancy = []
    ix = np.array([0, 1, 456, 767, 1101, 1170, 2247, 2303])
    ix = np.r_[ix, ix+N]
    forward_sample = np.empty((len(ix), 96, 11))
    for t in range(0, len(h), BATCH):
        rows = slice(t, t+BATCH)
        part = h[rows, dyn.START:]
        keep = (np.arange(48) >= np.rint(1000*part[:, :, 3])) & (part[:, :, 4] == 0)
        matrix, gn = jax.device_get(forward(z[rows], h[rows]))
        require(matrix.shape == (BATCH, 96, 11) and np.isfinite(matrix).all(), "Jacobian shape/values")
        require(np.all(matrix[~np.repeat(keep, 2, axis=1)] == 0), "ignored packets affected sensitivity")
        jac_hash.update(bytes32(matrix))
        x = matrix.astype(float)
        selected = (ix >= t) & (ix < t+BATCH)
        forward_sample[selected] = x[ix[selected]-t]
        diff = np.linalg.norm(x.swapaxes(1, 2) @ x - gn, axis=(1, 2))
        discrepancy.extend(diff/np.maximum(np.linalg.norm(gn, axis=(1, 2)), np.finfo(float).tiny))
        scores.append(measures(x, keep.sum(1), verify=True))
    require(np.max(discrepancy) < 1e-5, "normal-equation weighting mismatch")
    # Check a fixed subset of the actual 128-wide forward calls in both views.
    other = np.asarray(reverse_check(z[ix], h[ix]), dtype=float)
    require(np.isfinite(other).all(), "nonfinite reverse Jacobian")
    reverse_error = np.linalg.norm(forward_sample-other, axis=(1, 2))/np.linalg.norm(
        forward_sample, axis=(1, 2))
    subset = np.concatenate(scores)[ix]
    cross = measures(other, subset[:, 0, -1])
    fraction_gap = np.abs(subset[:, :, [2, 4]] - cross[:, :, [2, 4]])
    result = np.concatenate(scores).reshape(2, N, 3, len(FIELDS))
    check = dict(seed=seed, histories=len(h), z_sha256=sha256(bytes32(z)).hexdigest(),
                 input_sha256=sha256(bytes32(h)).hexdigest(), jacobian_sha256=jac_hash.hexdigest(),
                 max_gn_relative_difference=np.max(discrepancy), reverse_checks=len(ix),
                 max_reverse_relative_difference=np.max(reverse_error),
                 max_reverse_fraction_gap=np.nanmax(fraction_gap))
    print(seed, "verified", check, flush=True)
    return result, check


def write(name, data):
    path = OUT / f"projected_{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})
    print(path.name, len(data))


def report(z, parents, order, strong):
    summaries, runs, detail = [], [], []
    for view, label in enumerate(("nominal", "stress")):
        for flag, group in ((None, "all"), (True, "strong"), (False, "weak")):
            mask = np.ones(N, bool) if flag is None else strong == flag
            ids = np.unique(order[mask])
            draws = np.random.default_rng(92026).integers(len(ids), size=(2000, len(ids)))
            for k, param in enumerate(PARAMS):
                info = dict(view=label, preload=group, parameter=param, parents=len(ids), histories=mask.sum())
                x = z[:, view, :, k, :]
                means = np.stack([np.nanmean(x[:, order == pid], axis=(0, 1)) for pid in ids])
                if flag is not None:
                    for i, pid in enumerate(ids):
                        detail.append(dict(view=label, preload=group, parameter=param,
                                           parent_id=parents[pid], **dict(zip(FIELDS, means[i]))))
                sample = x[:, mask].reshape(-1, len(FIELDS))
                low, high = np.nanquantile(np.nanmean(means[draws], 1), [.025, .975], axis=0)
                for j, name in enumerate(FIELDS):
                    values = sample[:, j]
                    p05, median, p95 = np.nanquantile(values, [.05, .5, .95])
                    summaries.append(dict(**info, metric=name, points=len(values),
                        valid=np.isfinite(values).sum(), mean=np.nanmean(means[:, j]),
                        mean_lo=low[j], mean_hi=high[j], p05=p05, median=median, p95=p95))
                for i, seed in enumerate(SEEDS):
                    runs.append(dict(**info, seed=seed, **dict(zip(FIELDS, np.nanmean(x[i, mask], axis=0)))))
    write("summary", summaries)
    write("runs", runs)
    write("parents", detail)


def main():
    require(jax.default_backend() == "cpu", "run on CPU")
    h, parents, order, strong = histories()
    forward = jax.jit(jax.vmap(weight_jacobian))
    scores, checks = zip(*(evaluate(h, seed, forward) for seed in SEEDS))
    report(np.stack(scores), parents, order, strong)
    write("checks", checks)


if __name__ == "__main__":
    main()
