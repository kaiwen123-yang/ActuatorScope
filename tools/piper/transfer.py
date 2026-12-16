"""AS-P11IT. Single-axis encoder transfer on the AS-P11I simulated arm only.

Run from the repository root after generating the development simulations and
the three 2500-update single-axis checkpoints. No calibration or test folds
from the single-axis study are opened by this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from tools.bench.replay import ROOT, check, write_table
from tools.fork.model import ForkFormer
from tools.p11_arm_sim import assets, sha
from tools.p11_dag import locked, now, record
from tools.piper.graph import SEEDS, BATCH, digest
from tools.piper.score import H, load_data, metrics

STEPS = 2500
REGIMES = ("zero", "short", "full_head", "end_to_end")


def pretrained(base, seed):
    loc = base/"train"/f"fork_{seed}_2500"
    tag = json.loads((loc/"train.done").read_text())
    check(tag["exit_code"] == 0 and tag["step"] == STEPS and tag["model"] == "fork"
          and tag["seed"] == seed and not tag["hardware_feedback"], "invalid source job")
    weights = loc/"last.pt"
    check(sha(weights) == tag["outputs"][weights.name], "bad source checkpoint")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(state["step"] == STEPS and state["config"] == tag["config_sha"], "wrong source version")
    return state["model"], tag["outputs"][weights.name]


def pack(rx, u, y):
    # Both systems use relative coordinates and omit current. Input values are explicitly
    # zeroed for the missing sensor. There is no learned missing-current token in this model.
    zero = rx[:, -1, 1].copy()
    rx[..., :2] -= zero[:, None, None]
    rx[..., 5] = 0.
    plan = u[:, :, ::20] - zero[:, None, None]
    target = (y[:, :, H] - zero[:, None, None])*20.
    return tuple(torch.as_tensor(x, device="cuda", dtype=torch.float32)
                 for x in (rx, plan, target))


def single_axis(base):
    folder = base/"family"
    stamp = json.loads((folder/"train.done").read_text())
    check(stamp["output_sha256"] == sha(folder/"train.npz") and not stamp["hardware"],
          "single-axis simulation signature")
    with np.load(folder/"train.npz", allow_pickle=False) as src:
        pid = src["parent"]
        check(np.array_equal(pid, np.repeat(np.arange(512), 8)), "single-axis parents")
        take = pid % 4 != 0
        # The gain task requires a feedback law and is excluded from the open-loop decoder.
        check((src["gain"][take] == 0).all(), "feedback plan")
        return pack(src["rx"][take, -120:], src["plan"][take], src["labels"][take]), stamp["output_sha256"]


def arm_rx(x):
    """A 120 ms causal tape. First 4 slots hold the previous packet, then every fifth is fresh."""
    hist = x["received"][:, :, -25:].transpose(0, 1, 3, 2).reshape(-1, 25)
    tape = np.zeros((len(hist), 120, 8))
    tape[:, :, 0] = x["sent"][:, :, -120:].transpose(0, 1, 3, 2).reshape(-1, 120)
    k = np.arange(1, 121)
    tape[:, :, 1] = hist[:, k//5]
    tape[:, 4::5, 2] = np.diff(hist, axis=-1)*200
    tape[:, :, 3] = (k % 5+2)*.001
    tape[:, :, 4] = k % 5 != 0
    tape[:, :, 6] = .0001
    tape[:, :, 7] = 1.
    check(np.all(tape[:, :, 4].sum(1) == 96), "packet cadence")
    return tape


def arm_data(x, y, training):
    def rows(X):
        return X.transpose(0, 1, 4, 2, 3).reshape(-1, 7, 200)
    labels = rows(y["response"]).copy()
    labels[~np.repeat(training, 18)] = np.nan
    return pack(arm_rx(x), rows(x["commands"]), labels)


class Transfer(nn.Module):
    """Isolate the single-axis history encoder. New per-axis decoder, no arm graph."""
    def __init__(self, weights, seed, tune):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = ForkFormer("fork")
        if weights is not None:
            self.backbone.load_state_dict(weights)
        self.tune = tune
        if not tune:
            self.backbone.requires_grad_(False)
        self.register_buffer("mask", torch.ones(10, 10).tril())
        self.register_buffer("horizon", torch.eye(10))
        self.register_buffer("identity", torch.eye(6))
        self.register_buffer("latest", torch.tensor([4, 24, 44, 64, 84, 104, 119]))
        self.context = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 24))
        self.readout = nn.Sequential(nn.Linear(64, 64), nn.SiLU(),
                                     nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def encode(self, rx):
        return self.backbone.encode(rx, None)[0]

    def forward(self, rx, plan, node, code):
        z = self.context(self.encode(rx) if self.tune else code)
        # Seven causal history slots contribute angle and command error features.
        recent = rx.index_select(1, self.latest)
        held = recent[..., 4] != 0
        angle = recent[..., 1].masked_fill(held, 0.)
        error = (recent[..., 0]-recent[..., 1]).masked_fill(held, 0.)
        h = torch.cat((angle*20, error*20), -1)
        base = torch.cat((z, h, node), -1)
        causal = plan[:, :, None]*self.mask*12
        return self.readout(torch.cat([base[:, None, None].expand(-1, 7, 10, -1),
                                       causal, self.horizon.expand(len(plan), 7, 10, 10)], -1)).squeeze(-1)


def make_schedule(seed, parents, contexts, axes, steps):
    r = np.random.default_rng(seed)
    periods = []
    n = len(parents)
    count = n*contexts//BATCH
    while len(periods)*count < steps:
        motion = r.random((n, contexts)).argsort(1).T
        p = np.stack([r.permutation(n) for _ in range(contexts)])
        index = parents[p]*contexts + np.take_along_axis(motion, p, 1)
        periods.append((index[..., None]*axes+np.arange(axes)).reshape(count, BATCH*axes))
    return np.concatenate(periods)[:steps]


def attach(net, data, arm):
    rx, plan, target = data
    node = net.identity.repeat(len(rx)//6, 1) if arm else rx.new_zeros(len(rx), 6)
    if net.tune:
        code = rx.new_empty(len(rx), 0)
    else:
        with torch.no_grad():
            code = torch.cat([net.encode(block) for block in rx.split(128)])
    return rx, plan, node, code, target


def fit(run, target, train, sched, seed, name, weights, signature, short_test):
    use_source = name == "zero"
    tune = name == "end_to_end"
    done, file, output = run/"train.done", run/"last.pt", run/"pred.npy"
    steps = len(sched)
    sample_sha = hashlib.sha256(sched.astype("<i8").tobytes()).hexdigest()
    config = digest(name, seed, signature, sample_sha, short_test)
    if done.is_file():
        meta = json.loads(done.read_text())
        check(meta["exit"] == 0 and meta["config"] == config and meta["checkpoint"] == sha(file)
              and meta["prediction"] == sha(output), "stale transfer output")
        return np.load(output), meta["summary"]
    net = Transfer(weights, seed, tune).cuda()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.00075,
                            fused=True, capturable=True, weight_decay=.001)
    start, elapsed = 0, 0.
    if file.exists():
        saved = torch.load(file, map_location="cuda", weights_only=True)
        check(saved["config"] == config and 0 < saved["step"] <= steps, "transfer resume")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start, elapsed = saved["step"], saved["elapsed"]
    torch.cuda.reset_peak_memory_stats()
    train_set = attach(net, train, not use_source)
    draws = torch.as_tensor(sched, device="cuda")
    index = torch.empty_like(draws[0])

    def update():
        opt.zero_grad(set_to_none=True)
        rx, u, node, code, y = (tensor.index_select(0, index) for tensor in train_set)
        err = net(rx, u, node, code)-y
        loss = err.square().mean()+4*(err[:, 1:]-err[:, :1]).square().mean()
        loss.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        return torch.stack((loss.detach(), grad.detach()))

    graph = None
    torch.cuda.synchronize()
    t0 = time.monotonic()
    for i in range(start, steps):
        index.copy_(draws[i])
        if i-start < 6:
            stats = update()
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats = update()
            graph.replay()
        else:
            graph.replay()
        k = i+1
        if k % 500 == 0 or k == steps:
            loss, norm = stats.tolist()
            check(np.isfinite(loss+norm) and norm > 0, "invalid transfer gradient")
            elapsed += time.monotonic()-t0
            pending = file.with_suffix(".tmp")
            torch.save(dict(config=config, step=k, elapsed=elapsed, model=net.state_dict(),
                            optimizer=opt.state_dict()), pending)
            pending.replace(file)
            record(run/"heartbeat.json", dict(updated=now(), step=k, loss=loss, gradient=norm,
                                              checkpoint=sha(file)))
            print(run.name, k, "loss", round(loss, 5), "updates/s", round(k/elapsed), flush=True)
            t0 = time.monotonic()
    check(opt.state[net.readout[0].weight]["step"].item() == steps, "step count")
    with torch.no_grad():
        rx, plan, node, code, _ = attach(net, target, True)
        if use_source:
            node = torch.zeros_like(node)  # no target identity at zero shot
        out = [net(*args).cpu().numpy() for args in zip(*(t.split(128) for t in (rx, plan, node, code)))]
        prediction = np.concatenate(out).reshape(-1, 3, 6, 7, 10).transpose(0, 1, 3, 4, 2)/20
        check(np.isfinite(prediction).all(), "transfer prediction")
        probe = (rx[:32], plan[:32], node[:32], code[:32])
        altered = plan[:32].clone()
        altered[:, :, 5:] += .25
        torch.testing.assert_close(net(*probe)[:, :, :5],
                                   net(probe[0], altered, *probe[2:])[:, :, :5])
    np.save(output, prediction)
    summary = dict(regime=name, seed=seed, encoder="pretrained" if weights else "random",
                   updates=steps, batch_parents=BATCH, source_readout_parents=384 if use_source else 0,
                   H_train_parents=0 if use_source else 192, active_parameters=sum(
                       p.numel() for p in net.parameters() if p in opt.state),
                   train_s=elapsed, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                   sample_sha=sample_sha, inputs_sha=signature, prediction_sha=sha(output))
    record(done, dict(exit=0, config=config, checkpoint=sha(file), prediction=sha(output),
                      summary=summary, updated=now(), hardware_feedback=False))
    return prediction, summary


def calibrate(offset, target, parents):
    """Ridge affine correction per joint and lead time, fitted only on executed anchor trials."""
    ids = parents[:8]
    actual = target[2].cpu().numpy().reshape(-1, 3, 6, 7, 10)[ids, :, :, 0].transpose(0, 1, 3, 2)/20
    prior = offset[ids, :, 0]
    x = prior.reshape(24, 10, 6).astype(float)
    y = actual.reshape(x.shape).astype(float)
    check(np.isfinite(y).all(), "non-training calibration row")
    xc, yc = x-x.mean(0), y-y.mean(0)
    penalty = .01**2 * len(x)
    slope = ((xc*yc).sum(0) + penalty) / ((xc*xc).sum(0) + penalty)
    intercept = y.mean(0)-slope*x.mean(0)
    return slope*offset + intercept


def compare(stats, splits, out):
    rows = []
    contrasts = [(r, "pretrained", r, "random") for r in REGIMES]
    contrasts += [("short", "pretrained", "zero", "pretrained"),
                  ("end_to_end", "pretrained", "full_head", "pretrained")]
    for r, init, b, control in contrasts:
        for split in sorted(set(splits)-{"train"}):
            sel = np.flatnonzero(splits == split)
            draws = np.random.default_rng(111217).integers(0, len(sel), (10_000, len(sel)))
            for metric in ("absolute_mrad", "delta_mrad", "regret_mrad", "track200_mrad"):
                def parent_means(a, e):
                    return np.stack([stats[a, e, s][metric][sel].mean(1) for s in SEEDS])
                x, y = parent_means(r, init), parent_means(b, control)
                for seed, left, right in zip((*SEEDS, "mean"), (*x, x.mean(0)), (*y, y.mean(0))):
                    diff = left-right
                    lo, hi = np.quantile(diff[draws].mean(1), [.025, .975])
                    rows.append(dict(split=split, seed=seed, method=r+"_"+init, reference=b+"_"+control,
                                     metric=metric, parents=len(sel), avg=left.mean(), baseline=right.mean(),
                                     mean_diff=diff.mean(), lower95=lo, upper95=hi))
    write_table(out/"p11_arm_transfer.csv", rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=ROOT/"local")
    cli.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    cli.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    cli.add_argument("--source", type=Path, default=ROOT/"local/p11")
    cli.add_argument("--smoke", action="store_true")
    a = cli.parse_args()
    base = a.cache/("transfer_smoke_"+sha(Path(__file__))[:8] if a.smoke else "transfer")
    manifest = a.out/"p11_arm_parents.csv"
    splits, x, y = load_data(a.cache, manifest, assets(a.assets, False))
    src, src_sha = single_axis(a.source)
    train = np.flatnonzero(splits == "train")
    arm = arm_data(x, y, splits == "train")
    last = x["received"][:, :, -1, None, None, :]
    snapshots = [Path(__file__), Path(__file__).with_name("score.py"), ROOT/"tools/fork/model.py", manifest]
    lineage = digest([sha(f) for f in snapshots], src_sha, torch.__version__, np.__version__)
    stats, logs = {}, []
    steps = 32 if a.smoke else STEPS
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        state, ckpt_sha = pretrained(a.source, seed)
        for regime in ("zero", "full_head", "end_to_end"):
            single = regime == "zero"
            schedule = make_schedule(seed, np.arange(384) if single else train,
                                     8 if single else 3, 1 if single else 6, steps)
            for encoder in ("pretrained", "random"):
                use = encoder == "pretrained"
                folder = base/f"{regime}_{encoder}_{seed}"
                case = digest(lineage, ckpt_sha if use else "random")
                with locked(folder):
                    result, log = fit(folder, arm, src if single else arm, schedule, seed, regime,
                                      state if use else None, case, a.smoke)
                logs.append(dict(**log, source_checkpoint=ckpt_sha if use else "NA"))
                if not a.smoke:
                    stats[regime, encoder, seed] = metrics(result+last, y)
                    if single:
                        stats["short", encoder, seed] = metrics(calibrate(result, arm, train)+last, y)
    write_table(base/"jobs.csv", logs)
    if not a.smoke:
        compare(stats, splits, a.out)
        write_table(a.out/"p11_arm_transfer_jobs.csv", logs)


if __name__ == "__main__":
    main()
