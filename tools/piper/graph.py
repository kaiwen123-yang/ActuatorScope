"""AS-P11IG. Train joint graph ablations on already generated PiPER-H simulations.

Training is offline. Only the measured history and causal plan prefix enter
the predictor. No load, true drive setting or hidden state is provided.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch
from torch import nn

from tools.bench.replay import ROOT, check, write_table
from tools.fork.model import Graph
from tools.p11_arm_sim import assets, model, sha
from tools.p11_dag import locked, now, record
from tools.piper.score import H, causal, load_data, metrics, write_scores

SEEDS = (5101, 5102, 5103)
MODES = ("independent", "local", "chain", "chain_flat", "dense", "shuffle")
BATCH, WIDTH, STEPS = 32, 48, 20_000


def mass_bias(urdf, q):
    """Nominal link inertia only, at last received pose. No actual payload or rotor inertia."""
    m = model(urdf, 0.)
    m.dof_armature[:] = 0
    d = mj.MjData(m)
    rows = []
    for joints in q.reshape(-1, 6):
        d.qpos[:] = joints
        mj.mj_forward(m, d)
        M = np.empty((6, 6))
        mj.mj_fullM(m, M, d.qM)
        scale = np.sqrt(np.diag(M))
        C = np.abs(M) / np.outer(scale, scale)
        np.fill_diagonal(C, 0.)
        rows.append(np.log1p(4*C))
    return np.array(rows)


def features(x):
    hist, planned, last = causal(x)
    history = hist.reshape(-1, 6, 22).copy()
    history[:, :, 1:11] *= 50
    history[:, :, 11:] *= 20
    # Each token contains its own axis's context and the known command prefix.
    # 7 plans x 10 scoring times x 6 joints, each row with 48 features.
    future = planned.reshape(-1, 7, 6, 10)*12
    shape = (len(history), 7, 10, 6)
    z = np.empty(shape+(48,), dtype=np.float32)
    z[..., :22] = history[:, None, None]
    z[..., 22:32] = future[:, :, None] * np.tri(10)[:, None, :]
    z[..., 32:42] = np.eye(10)[:, None, :]
    z[..., 42:48] = np.eye(6)
    return z, last


class ArmHead(nn.Module):
    """One shared displacement map. Graph inputs at a given time have identical permissions."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.embed = nn.Sequential(nn.Linear(48, WIDTH), nn.SiLU())
        self.message = Graph(WIDTH, "chain" if mode in ("shuffle", "chain_flat") else mode)
        self.read = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))
        # Move the original shuffle topology outside the CUDA launch graph.
        order = torch.tensor([0, 2, 4, 1, 5, 3])
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort())

    def forward(self, z, bias):
        x = self.embed(z).reshape(-1, 6, WIDTH)
        c = bias[:, None].expand(-1, 70, 6, 6).reshape(-1, 6, 6)
        if self.mode == "local":
            q, k, v = self.message.mix(x).chunk(3, -1)
            mixed = x + self.message.out(torch.sigmoid(q*k)*v)
        elif self.mode == "shuffle":
            src = x.index_select(1, self.inverse)
            edge = c.index_select(1, self.inverse).index_select(2, self.inverse)
            mixed = self.message(src, edge).index_select(1, self.order)
        else:
            mixed = self.message(x, torch.zeros_like(c) if self.mode == "chain_flat" else c)
        return self.read(mixed).reshape(z.shape[:-1])


def draws(train, seed, steps):
    rng = np.random.default_rng(seed)
    result = []
    # Each 18 updates uses all 192 parents x 3 motion contexts exactly once.
    while len(result)*18 < steps:
        movement = rng.random((len(train), 3)).argsort(1).T
        parents = np.stack([rng.permutation(len(train)) for _ in range(3)])
        row = train[parents]*3 + np.take_along_axis(movement, parents, 1)
        result.append(row.reshape(18, BATCH))
    return np.concatenate(result)[:steps]


def digest(*items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def train_job(data, schedule, signature, folder, mode, seed, smoke):
    x, c, target = data
    steps = len(schedule)
    args = dict(mode=mode, seed=seed, updates=steps, batch=BATCH, input_sha=signature,
                sample_sha=hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest())
    key = digest(args)
    end, ckpt = folder/"done.json", folder/"last.pt"
    if end.is_file():
        done = json.loads(end.read_text())
        check(done["key"] == key and done["exit"] == 0 and done["checkpoint"] == sha(ckpt)
              and done["prediction"] == sha(folder/"prediction.npy"), "changed completion")
        print("REUSE", mode, seed)
        return done["summary"]
    torch.manual_seed(seed)
    net = ArmHead(mode).cuda()
    lr = torch.tensor(.001, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, capturable=True, fused=True, weight_decay=.001)
    start, duration, max_norm = 0, 0., 0.
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cuda", weights_only=True)
        check(state["key"] == key and 0 < state["k"] <= steps, "checkpoint mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        lr = opt.param_groups[0]["lr"]
        start, duration, max_norm = state["k"], state["duration"], state["max_norm"]
    index = torch.empty(BATCH, dtype=torch.long, device="cuda")
    plan = torch.as_tensor(schedule, device="cuda")
    rate = .000055 + .000945*(1+torch.cos(torch.arange(steps, device="cuda")*np.pi/steps))/2

    def step():
        opt.zero_grad(set_to_none=True)
        est = net(x.index_select(0, index), c.index_select(0, index))
        err = est-target.index_select(0, index)
        loss = err.square().mean()+4*(err[:, 1:]-err[:, :1]).square().mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        return torch.stack([loss.detach(), norm.detach()])

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    timer = time.monotonic()
    graph = None
    for i in range(start, steps):
        index.copy_(plan[i])
        lr.copy_(rate[i])
        if i < start+6:
            stats = step()
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats = step()
            graph.replay()
        else:
            graph.replay()
        k = i+1
        if k % 500 == 0 or k == steps:
            loss, norm = stats.tolist()
            check(np.isfinite(loss+norm) and norm > 0, "gradient")
            duration += time.monotonic()-timer
            max_norm = max(max_norm, norm)
            tmp = ckpt.with_suffix(".part")
            torch.save(dict(key=key, k=k, duration=duration, max_norm=max_norm,
                            model=net.state_dict(), opt=opt.state_dict()), tmp)
            tmp.replace(ckpt)
            record(folder/"heartbeat.json", dict(args, k=k, sampled_norm=norm, sampled_loss=loss,
                                                 checkpoint=sha(ckpt), updated=now()))
            if k % 5000 == 0 or k == steps:
                print(mode, seed, k, round(loss, 7), round(k/duration), "updates/s", flush=True)
            timer = time.monotonic()
    check(int(opt.state[net.embed[0].weight]["step"].item()) == steps, "optimizer step count")
    active = sum(v.numel() for v in net.parameters() if v in opt.state)
    with torch.inference_mode():
        take = plan[:1].flatten() if smoke else torch.arange(len(x), device="cuda")
        pred = [net(x[b], c[b]).cpu().numpy() for b in take.split(32)]
        pred = np.concatenate(pred)
        check(np.isfinite(pred).all(), "predictions")
        np.save(folder/"prediction.npy", pred, allow_pickle=False)
    summary = dict(**args, active_parameters=active, train_s=duration, updates_per_s=steps/duration,
                   sampled_max_grad=max_norm, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                   prediction_sha=sha(folder/"prediction.npy"))
    record(end, dict(key=key, exit=0, summary=summary, checkpoint=sha(ckpt),
                     prediction=summary["prediction_sha"], finished=now(), hardware_feedback=False))
    return summary


def tests(x, z, c):
    altered = {k: v[:1].copy() for k, v in x.items()}
    altered["commands"][:, :, :, 91:] += 1.
    np.testing.assert_array_equal(features(altered)[0][:, :, :5], z[:3, :, :5].cpu().numpy())
    for mode in MODES:
        net = ArmHead(mode).cuda()
        a = z[:3].clone().requires_grad_()
        a.data[:, 1] = a.data[:, 0]
        p = net(a, c[:3])
        torch.testing.assert_close(p[:, 1], p[:, 0])
        p[:, 0, 0, 0].sum().backward()
        check(a.grad[:, 0, 1:].abs().sum() == 0 and a.grad[:, 1:].abs().sum() == 0,
              "unrelated query accessed")
        if mode in ("local", "independent"):
            check(a.grad[:, 0, 0, 1:].abs().sum() == 0, "independent control mixed joints")
        if mode == "shuffle":
            net.message.mode = "shuffle"
            net.mode = "direct"
            torch.testing.assert_close(net(a, c[:3]), p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT/"local")
    p.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--smoke", action="store_true", help="256 updates per variant on train only")
    args = p.parse_args()
    source = assets(args.assets, False)
    paths = [Path(__file__), Path(__file__).with_name("score.py"), args.out/"p11_arm_parents.csv"]
    signature = digest([sha(f) for f in paths], inspect.getsource(Graph), torch.__version__,
                       mj.__version__, np.__version__)
    splits, x, y = load_data(args.cache, paths[-1], source)
    train = np.flatnonzero(splits == "train")
    check(len(train) == 192, "parent count")
    z, last = features(x)
    target = (y["response"][:, :, :, H]-last[:, :, None]).reshape(-1, 7, 10, 6)*20
    target[np.repeat(splits != "train", 3)] = np.nan  # no evaluation label in learner
    data = tuple(torch.as_tensor(a, dtype=torch.float32, device="cuda")
                 for a in (z, mass_bias(source, last), target))
    tests(x, *data[:2])
    base = args.cache/("graph_smoke" if args.smoke else "graph")
    logs, scored = [], {}
    seeds, steps = ((5101,), 256) if args.smoke else (SEEDS, STEPS)
    for seed in seeds:
        schedule = draws(train, seed, steps)
        for mode in MODES:
            folder = base/f"{mode}_{seed}"
            with locked(folder):
                logs.append(train_job(data, schedule, signature, folder, mode, seed, args.smoke))
            if not args.smoke:
                est = np.load(folder/"prediction.npy", allow_pickle=False).reshape(-1, 3, 7, 10, 6)
                scored[mode, seed] = metrics(est/20+last[:, :, None], y)
    write_table(base/"jobs.csv", logs)
    if args.smoke:
        return
    # Keep per-seed per-context outcomes in controlled storage. Average within parent before inference.
    by_seed, average = [], {}
    for seed in seeds:
        per_seed = {m: scored[m, seed] for m in MODES}
        paired = write_scores(per_seed, splits, base, f"seed{seed}", "local")
        by_seed.extend(dict(seed=seed, **r) for r in paired)
    for m in MODES:
        average[m] = {k: np.mean([scored[m, s][k] for s in seeds], axis=0)
                      for k in scored[m, seeds[0]] if k != "choice"}
    write_table(args.out/"p11_arm_graph_jobs.csv", logs)
    write_table(args.out/"p11_arm_graph_seeds.csv", by_seed)
    write_scores(average, splits, args.out, "p11_arm_graph", "local")


if __name__ == "__main__":
    main()
