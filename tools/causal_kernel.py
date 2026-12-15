"""AS-009K. Position-only, causal development control. No hardware or v1 data."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve, toeplitz
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'continuous_v3'
LOCAL = ROOT / 'local'
OUT = ROOT / 'results'
VIEWS = ('nominal', 'stress')
BRANCHES = ('original', 'early+', 'early-', 'late+', 'late-', 'hold40', 'hold100', 'hold160', 'last_only')
PREFIX = (200, 1, 1, 101, 101, 40, 100, 160, 199)


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype='<f4').tobytes(order='F')).hexdigest()


def branches(split, field):
    # Inference calls this loader with 'plan' only. Never import isense.
    assert field in ('plan', 'q')
    file = LOCAL / 'branches' / f'{split}.mat'
    value = loadmat(file, variable_names=[field])[field]
    with (OUT / 'branch_manifest.csv').open() as f:
        rows = [row for row in csv.DictReader(f) if row['split'] == split]
    assert value.shape == (200, int(rows[0]['traces']), len(rows))
    for j, row in enumerate(rows):
        assert row['branch'] == BRANCHES[j]
        assert int(row['shared_ms']) == PREFIX[j]
        assert digest(value[:, :, j]) == row[f'{field}_sha256']
    return value.transpose(1, 2, 0).astype(float)


def histories(split, step):
    s = loadmat(RAW / split / 'signals.mat', variable_names=['past', 'stress'])
    assert step in (10, 17, None)
    ix = 199 - step * np.arange(8, -1, -1) if step else np.arange(150, 200)
    return np.stack([s[key][ix, :6, :].transpose(2, 0, 1) for key in ('past', 'stress')]).astype(float)


def convolve(u, kernels):
    # The row for response q(t+1) sees only commands through u(t-1).
    n, k, length = u.shape
    effects = np.zeros((n, k, length))
    for i in range(n):
        for j in range(k):
            for start, stop, taps in ((0, 100, kernels[i, :199]), (100, 200, kernels[i, 199:])):
                effects[i, j, start+1:] += np.convolve(u[i, j, start:stop], taps)[:199-start]
    return effects


def fit_responses(plan, q):
    # Regress each history's response to +/- probe pairs on a common
    # pulse basis. Opposite signs cancel the intercept; regularization
    # avoids division by the pulse's zero leading sample.
    taps = []
    for start, j in ((0, 1), (100, 3)):
        step = (plan[:, j, start:] - plan[:, j+1, start:]) / 2
        pulse = .025 * np.sin(np.pi * np.arange(100) / 100)**2
        pulse = np.pad(pulse, (0, 100-start))
        assert np.max(np.abs(step - pulse)) < 1e-8
        x = toeplitz(np.r_[0., pulse[:-1]], np.zeros(len(pulse)-1))
        y = (q[:, j, start:] - q[:, j+1, start:]) / 2
        taps.append(solve(x.T @ x + 1e-5*np.eye(x.shape[1]), x.T @ y.T, assume_a='pos').T)
    taps = np.column_stack(taps)
    intercept = np.mean(q - convolve(plan - plan[:, :, :1], taps), axis=1)
    return intercept, taps


def design(h, origin):
    orient = np.where(origin < h[:, -1, 0], -1., 1.)
    u, q, v, age, rep, current = h.transpose(2, 0, 1)
    u = (u - origin[:, None]) * orient[:, None]
    q = (q - origin[:, None]) * orient[:, None]
    v = v * orient[:, None]
    current = current * orient[:, None]
    qe = q + age*v
    return np.column_stack([u/.2, q/.05, v/3, age/.005, rep, current/2,
                            (u-q).clip(-.1,.1)/.10, qe[:, -1]/.01, q[:, -1]/.01,
                            v[:, -1]/5, current[:, -1]/2]), orient


def fit_kernel(x, y):
    # Linear ridge plus RBF ridge on its residuals. Two views per trajectory.
    mean = x.mean(axis=0)
    z = x-mean
    bias = y.mean(axis=0)
    weights = solve(z.T @ z + 2*np.eye(z.shape[1]), z.T @ (y-bias), assume_a='pos')

    def kernel(a):
        return np.exp(-cdist(a, z, 'sqeuclidean')/(2*z.shape[1]))

    residual = solve(kernel(z) + .02*np.eye(len(z)), y-bias-z @ weights, assume_a='pos')

    def predict(features):
        a = features-mean
        return bias + a @ weights + kernel(a) @ residual

    return predict


def fit(h, plan, q):
    intercept, taps = fit_responses(plan, q)
    hist = np.concatenate(h)
    assert np.all(plan[:, :, 0] == plan[:, :1, 0])
    # The very first response uses history only.
    x0, s0 = design(hist, hist[:, -1, 1])
    first = fit_kernel(x0, (np.tile(q[:, 0, 0], 2)-hist[:, -1, 1])*s0)
    origin = np.tile(plan[:, 0, 0], 2)
    x, sign = design(hist, origin)
    targets = np.column_stack([(np.tile(intercept[:, 1:], (2, 1))-origin[:, None])*sign[:, None],
                               np.tile(taps, (2, 1))])
    later = fit_kernel(x, targets)

    def predict(history, commands):
        assert np.all(commands[:, :, 0] == commands[:, :1, 0])
        a0, d0 = design(history, history[:, -1, 1])
        initial = history[:, -1, 1] + d0*first(a0)
        origin = commands[:, 0, 0]
        a, d = design(history, origin)
        estimate = later(a)
        base = np.column_stack([initial, origin[:, None] + d[:, None]*estimate[:, :199]])
        return base[:, None] + convolve(commands-commands[:, :, :1], estimate[:, 199:])

    return predict


def legacy_features(h, p):
    # AS-009R full features from forecast_inputs.m + current_robust.m.
    # This deliberately preserves the five future anchor values.
    s = np.where(p[:, 0] < h[:, -1, 0], -1., 1.)
    u, q, v, age, rep, i = h.transpose(2, 0, 1)
    u = (u - p[:, :1])*s[:, None]
    q = (q - p[:, :1])*s[:, None]
    v = v*s[:, None]
    i = i*s[:, None]
    e = u-q

    def decay(z, tau):
        w = np.exp(np.arange(1-z.shape[1], 1)/tau)
        return z @ w/w.sum()

    features = [q[:, -1], q[:, -3:].mean(1), q[:, -6:].mean(1),
                v[:, -3:].mean(1), v[:, -7:].mean(1), u[:, -1], age[:, -1], rep[:, -1],
                (p[:, [19, 49, 99, 149, 199]]-p[:, :1])*s[:, None]]
    times = np.linspace(-1, 1, 50)
    for pulse in (e, u, e.clip(-.1, .1), np.sign(e)*np.maximum(0, np.abs(e)-.1)):
        features.extend([pulse.mean(1), (pulse**2).mean(1), np.abs(pulse).max(1),
                         (pulse*times).mean(1), decay(pulse, 4), decay(pulse, 16)])
    features.extend([i[:, -1], i[:, -5:].mean(1), i[:, -15:].mean(1),
                     i.mean(1), (i**2).mean(1), (i*times).mean(1), decay(i, 4), decay(i, 16)])
    return np.column_stack(features), s


def legacy(plan, q, commands):
    # Independently refit angle rows only. The original linear solves
    # factorize by target, so omitting shaft torque does not change q.
    h = np.concatenate(histories('train', None))
    original = np.tile(plan[:, 0], (2, 1))
    x, s = legacy_features(h, original)
    y = (np.tile(q[:, 0], (2, 1))-original)*s[:, None]/.1
    mean = x.mean(axis=0)
    scale = np.sqrt(((x-mean)**2).sum(0)/(len(x)-2)).clip(1e-6)
    model = fit_kernel((x-mean)/scale, y)
    values = []
    for hist in histories('val', None):
        forecasts = []
        for p in commands.transpose(1, 0, 2):
            feats, d = legacy_features(hist, p)
            forecasts.append(p + .1*d[:, None]*model((feats-mean)/scale))
        values.append(np.stack(forecasts, axis=1))
    return np.stack(values)


def save_predictions(name, pred, plan):
    assert pred.shape == (2, 384, 9, 200) and np.isfinite(pred).all()
    costs = np.sqrt(np.mean((pred[:, :, :5] - plan[None, :, :1])**2, -1))
    np.save(LOCAL / f'{name}_all.npy', pred)
    np.save(LOCAL / f'{name}.npy', pred[:, :, :5])
    np.save(LOCAL / f'{name}_choices.npy', costs.argmin(-1))


def train_and_predict():
    plan = branches('train', 'plan')
    q = branches('train', 'q')
    commands = branches('val', 'plan')
    assert plan.shape == q.shape == (768, 5, 200)
    fixed = np.mean(np.sqrt(np.mean((q-plan[:, :1])**2, -1)), axis=0).argmin()
    for step in (10, 17):
        model = fit(histories('train', step), plan, q)
        values = []
        for hist in histories('val', step):
            pred = model(hist, commands)
            for j, b in enumerate(PREFIX):
                stop = min(200, b+1)
                assert np.array_equal(pred[:, j, :stop], pred[:, 0, :stop])
            # Check an isolated first-request perturbation in addition to
            # the recorded variants, which all share their first request.
            changed = commands[:, :1].copy()
            changed[:, :, 0] += .02
            assert np.allclose(model(hist, changed)[:, 0, 0], pred[:, 0, 0], rtol=0, atol=1e-12)
            values.append(pred)
        save_predictions(f'causal_kernel_{step}', np.stack(values), commands)
    save_predictions('causal_kernel_legacy', legacy(plan, q, commands), commands)
    return int(fixed)


def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def read_rows(path):
    with (OUT / path).open() as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with (OUT / path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(x):
    return x.reshape(-1, 2).mean(axis=-1)


def p95(x):
    return np.sort(paired(x))[int(np.ceil(.95*len(x)/2))-1]


def score(fixed):
    # This is the first access to development validation q. Reopen forecasts from disk.
    commands = branches('val', 'plan')
    truth = branches('val', 'q')
    costs = rms(truth[:, :5]-commands[:, :1])
    optimum = costs.min(axis=1)
    old = read_rows('current_robust_pairs.csv')
    manifest = [r for r in read_rows('continuous_manifest.csv') if r['split']=='val']
    assert [int(r['local_column']) for r in manifest] == list(range(1, 385))
    assert [r['pair_id'] for r in manifest[::2]] == [r['pair_id'] for r in manifest[1::2]]
    parents = [r['parent_id'] for r in manifest[::2]]
    assert parents[:96] == parents[96:] and len(set(parents)) == 96
    draws = np.random.default_rng(92026).integers(96, size=(2000, 96))
    summary, diagnostics, pair_rows = [], [], []
    for name, step in [('causal_kernel_10', 10), ('causal_kernel_17', 17), ('causal_kernel_legacy', 1)]:
        saved = np.load(LOCAL / f'{name}_all.npy')
        choices = np.load(LOCAL / f'{name}_choices.npy')
        assert np.array_equal(saved[:, :, :5], np.load(LOCAL / f'{name}.npy'))
        assert np.array_equal(choices, rms(saved[:, :, :5]-commands[:, :1]).argmin(-1))
        for v, view in enumerate(VIEWS):
            pred = saved[v]
            e = pred-truth
            diff = e-e[:, :1]
            ref = rms(e[:, 0])
            if step == 1:
                scores = np.array([float(row['rmse200']) for row in old if row['features'] == 'full'
                                   and row['profile'] == view and row['target'] == 'angle_rad'])
                assert scores.shape == (192,)
                assert np.max(np.abs(scores-paired(ref))) < 1e-11
            key = dict(model=name, view=view, interval_ms=step, frames=50 if step == 1 else 9,
                       parents=96, pairs=192, traces=384)
            pulse = []
            for j in range(1, 9):
                b = PREFIX[j]
                cutoff = min(b+1, 200)
                assert np.array_equal(truth[:, j, :cutoff], truth[:, 0, :cutoff])
                pre = pred[:, j, :cutoff]-pred[:, 0, :cutoff]
                post = post95 = source = None
                if cutoff < 200:
                    value = rms(diff[:, j, cutoff:])
                    post, post95 = value.mean(), p95(value)
                    source = rms(truth[:, j, cutoff:]-truth[:, 0, cutoff:]).mean()
                    if j <= 4:
                        pulse.append(value)
                diagnostics.append(dict(**key, branch=BRANCHES[j], shared_ticks=b,
                    invariant_ticks=cutoff, pre_max_rad=np.abs(pre).max(),
                    pre_rms_rad=rms(pre).mean(), pre_over_1e_minus6=int((rms(pre)>1e-6).sum()),
                    pre_b_only_rms_rad=rms(pre[:, :b]).mean(), post_ticks=200-cutoff,
                    truth_effect_rad=source, effect_rmse_rad=post, effect_p95_rad=post95,
                    q_rmse_rad=rms(e[:, j]).mean()))
            value = np.mean(pulse, axis=0)
            chosen = costs[np.arange(len(costs)), choices[v]]
            pair_metrics = {'q_rmse': paired(ref), 'effect_rmse': paired(value),
                            'regret': paired(chosen-optimum)}
            for i, row in enumerate(manifest[::2]):
                pair_rows.append(dict(model=name, view=view, pair_id=row['pair_id'],
                                      parent_id=row['parent_id'], moving=row['moving'],
                                      **{k+'_rad': a[i] for k, a in pair_metrics.items()}))
            intervals = {}
            for label, metric in pair_metrics.items():
                parent_avg = metric.reshape(2, 96).mean(0)
                low, high = np.quantile(parent_avg[draws].mean(1), [.025, .975])
                intervals[label+'_p025_rad'] = low
                intervals[label+'_p975_rad'] = high
            summary.append(dict(**key, **{f'q_rmse_{t}_rad': rms(e[:, 0, :t]).mean()
                                        for t in (20, 50, 100, 200)},
                                q_p95_rad=p95(ref), effect_rmse_rad=value.mean(),
                                effect_p95_rad=p95(value), fixed=BRANCHES[fixed],
                                fixed_regret_rad=(costs[:, fixed]-optimum).mean(),
                                regret_rad=(chosen-optimum).mean(),
                                worse_than_fixed=int((chosen>costs[:, fixed]+1e-10).sum()),
                                worst_regret_rad=(chosen-optimum).max(), **intervals))
            print(name, view, 'q, effect, regret (mrad)', np.round(1000*np.array(
                  [ref.mean(), value.mean(), (chosen-optimum).mean()]), 5))
    write_rows('causal_kernel.csv', summary)
    write_rows('causal_kernel_branches.csv', diagnostics)
    write_rows('causal_kernel_pairs.csv', pair_rows)


if __name__ == '__main__':
    score(train_and_predict())
