"""Export one static 7-plan x 4-mode solver to a private ONNX replay pack.

No network training, TensorRT installation or hardware access is required.
The shared pack helpers are also used for learned residual heads.
"""
import argparse
import io
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from host import distribution
from replay import sample
from servo import BANK, H, STEP, rollout, losses
from study import atomic, digest, encode, csv_bytes, version, heartbeat

INPUTS = ("state", "weight", "reference", "action")
OUTPUTS = ("forecast", "cost")


class Servo(nn.Module):
    def __init__(self):
        super().__init__()
        p = BANK[:4]
        self.register_buffer("coeffs", torch.tensor(p.T, dtype=torch.float32))
        self.register_buffer("delay", torch.tensor(np.eye(4)[p[:, 4].astype(int)-1].T,
                                                   dtype=torch.float32))

    def forward(self, state, weight, reference, action):
        kp, kd, limit, filt, _, ki, friction, conditional = self.coeffs.unbind()
        q, v, z, f, u1, u2, u3, u4, bias, _, _ = state.unbind(-1)
        w0, w1, w2, w3 = self.delay.unbind()
        q0 = (weight * q).sum()
        path = []
        for t in range(H):
            if t % STEP == 0:
                sensor = path[t-3] if t else q0
                u = torch.clamp(reference[t+8] + action[:, 0:1] * (reference[t] - sensor)
                                + action[:, 1:2] * (reference[t+20] - reference[t]), -240., 240.)
            pending = u1*w0 + u2*w1 + u3*w2 + u4*w3
            u1, u2, u3, u4 = u, u1, u2, u3
            f = f + filt * (pending - f)
            e = f - q
            raw = kp * e - kd * v + z
            acc = torch.minimum(limit, torch.maximum(-limit, raw))
            dz = ki * e
            dz = torch.where(conditional == 0, dz + .06 * (acc - raw),
                             torch.where((raw - acc) * e > 0, 0., dz))
            v = v + (acc - friction * (v / (.11 + v.abs())) + bias)
            q = q + v
            z = torch.clamp(z + dz, -.16, .16)
            # Delay queues can broadcast the initial segment over candidates.
            path.append(q.expand(action.shape[0], -1))
        y = torch.stack(path, dim=-1)
        cost = (y.float() - reference[1:H+1].float()).square().mean(dim=-1).sqrt()
        return y.float(), (cost * weight.float()).sum(-1)


def inputs(n):
    rows = [sample(i, 4, 7) for i in range(n)]
    native, expected = [], []
    for z, w, r, action in rows:
        y = rollout(z, w, r, action)
        native.append(y)
        expected.append(losses(y, w, r, False))
    data = {name: np.asarray(values, dtype=np.float32) for name, values in zip(INPUTS, zip(*rows))}
    return data, (np.stack(native), np.stack(expected))


def check_finite(data):
    if not all(np.isfinite(a).all() for a in data):
        raise ValueError("nonfinite export")


def compare(key, result, oracle, ms):
    check_finite(result)
    y, cost = result
    q, ref = oracle
    assert y.shape == q.shape and cost.shape == ref.shape
    a, b = cost.argmin(-1), ref.argmin(-1)
    gap = ref[np.arange(len(a)), a] - ref.min(-1)
    return dict(backend=key, cases=len(y), choices_changed=int((a != b).sum()),
                qmax_mrad=np.abs(y - q).max(), qrmse_mrad=np.mean((y-q)**2)**.5,
                costmax_mrad=np.abs(cost - ref).max(), mean_flip_gap_mrad=gap.mean(),
                max_flip_gap_mrad=gap.max(), **distribution(ms))


def eager(model, data):
    n = len(next(iter(data.values())))
    duration = []
    arrays = []
    for k in [-1, *range(n)]:
        inp = [torch.from_numpy(arr[k]) for arr in data.values()]
        start = perf_counter_ns()
        with torch.inference_mode():
            value = [t.detach().cpu().numpy() for t in model(*inp)]
        elapsed = (perf_counter_ns() - start) / 1e6
        if k >= 0:
            duration.append(elapsed)
            arrays.append(value)
    return tuple(map(np.stack, zip(*arrays))), duration


def onnx_cpu(path, data):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if [v.name for v in session.get_inputs()] != list(data):
        raise ValueError("unused or reordered input")
    n = len(next(iter(data.values())))
    duration, values = [], []
    for k in [-1, *range(n)]:
        batch = {name: a[k] for name, a in data.items()}
        start = perf_counter_ns()
        result = session.run(list(OUTPUTS), batch)
        elapsed = (perf_counter_ns() - start) / 1e6
        if k >= 0:
            duration.append(elapsed)
            values.append(result)
    return tuple(map(np.stack, zip(*values))), duration


def export_onnx(out, model, data):
    import onnx

    args = tuple(torch.from_numpy(arr[0]) for arr in data.values())
    path = out / "static.onnx"
    with torch.no_grad():
        torch.onnx.export(model, args, str(path), input_names=list(data), output_names=list(OUTPUTS),
                          opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(path))
    return path


def pack(out, path, data, fp32, info):
    """Each row is one static inference. Expected values are kept out of inputs."""
    buf = io.BytesIO()
    np.savez(buf, **data, forecast=fp32[0], cost=fp32[1])
    static = buf.getvalue()
    atomic(out / "cases.npz", static)
    receipt = dict(schema=1, model_sha256=digest(path.read_bytes()), cases_sha256=digest(static),
                   hardware_feedback=False, versions={p: version(p) for p in
                                                      ("torch", "onnx", "onnxruntime", "numpy")},
                   input_names=list(data), output_names=list(OUTPUTS), scope=info)
    atomic(out / "pack.json", encode(receipt))
    print("verified pack", receipt, flush=True)


def run(out, n):
    torch.set_num_threads(1)
    if not 2 <= n <= 128:
        raise ValueError("2 to 128 synthetic parents")
    out.mkdir(parents=True, exist_ok=True)
    state = dict(status="running", parents=n, hardware=False)
    with heartbeat(out, state):
        print("Preparing reference", n, flush=True)
        data, oracle = inputs(n)
        model = Servo().eval()
        fp32, ms = eager(model, data)
        state["last_checkpoint"] = "cpu_float32"
        rows = [compare("torch_fp32_vs_fp64", fp32, oracle, ms)]
        path = export_onnx(out, model, data)
        state["last_checkpoint"] = "onnx"
        ort, ms = onnx_cpu(path, data)
        rows.append(compare("ort_fp32_vs_torch_fp32", ort, fp32, ms))
        # CPU FP16 is a stress test. No substitution for a TensorRT engine.
        half, ms = eager(model.half(), {k: v.astype(np.float16) for k, v in data.items()})
        rows.append(compare("torch_fp16_vs_torch_fp32", half, fp32, ms))
        for row in rows:
            print(row, flush=True)
        report = csv_bytes(rows)
        atomic(out / "p11_control_export.csv", report)
        if max(r["qmax_mrad"] for r in rows[:2]) > .005:
            raise ValueError("static FP32 error exceeds 0.005 mrad")
        pack(out, path, data, fp32, "synthetic 7x4 branch solver, no history encoding")
        state.update(status="passed", exit=0, output=digest(report))
        atomic(out / "summary.json", encode(state))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parents", type=int, default=128)
    args = cli.parse_args()
    run(args.out, args.parents)
