"""Verify and export a trained ForkFormer decision head, validation inputs only.

Physics tapes are *inputs*. Its measured time excludes their computation.
No learned confidence threshold or calibration is used by this diagnostic.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fork.data import arrays, FIELDS
from fork import model as original
from p11_family import digest as file_sha, load
from export_servo import compare, eager, onnx_cpu, export_onnx, pack
from study import csv_bytes, atomic, encode, digest, heartbeat


def load_model(folder):
    done = json.loads((folder / "train.done").read_bytes())
    if (done["status"] != "done" or done["exit_code"] != 0 or done["hardware_feedback"] or
            done["model"] not in ("fork", "transformer")):
        raise ValueError("expected verified simulation-only fork or transformer")
    for name in ("best.pt", "validation.npz"):
        if done["outputs"][name] != file_sha(folder/name):
            raise ValueError("damaged training output")
    state = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    net = original.ForkFormer(done["model"])
    net.load_state_dict(state["model"], strict=True)
    return net.eval(), done


def clean_static(rx):
    """A fixed 120-slot prefix maximum for exporters lacking aten::cummax."""
    valid = (rx[..., 4] == 0) & (rx[..., 3] >= 0)
    raw = torch.where(valid[..., None], rx, torch.zeros_like(rx))
    u = rx[..., 0]
    a, v, age, _, i, quant, known = raw[..., 1:].unbind(-1)
    k = torch.arange(120, device=u.device, dtype=rx.dtype)
    seen = torch.where(valid[:, None] & (k[:, None] >= k[None, :]), k, -1000.).amax(-1)
    dt = (k-F.pad(seen[:, :-1], (1, 0), value=-1000.)).clamp(1, 16)
    return torch.stack([u*5, a*8, v/8, i/4, (u-a)*6, (u-F.pad(u[:, :-1], (1, 0)))*10,
                        1-valid.float(), dt/8, age*250, known, quant*2000, (k-1000*age)/120], -1), valid


class Choice(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rx, state, prior, innovation, A, B, events, base, reference):
        # Neither architecture uses f80. Other variants require separate inputs.
        x = (rx, rx.new_zeros(80), state, prior, innovation, A, B, events, base)
        y = self.net(*(v[None] for v in x))[0][0]
        return y, (y-reference).square().mean(-1).sqrt()


def run(folder, out, n):
    torch.set_num_threads(1)
    if n not in (4, 128):
        raise ValueError("choose 4 or 128 validation parents")
    out.mkdir(parents=True, exist_ok=True)
    net, done = load_model(folder)
    job = dict(status="running", training=done["job_id"], checkpoint=done["outputs"]["best.pt"],
               best_step=done["best_step"], parents=n, seed=done["seed"])
    with heartbeat(out, job):
        data = {name: arr[:8*n] for name, arr in zip(FIELDS, arrays("validation")) if name != "f80"}
        data["reference"] = np.asarray(1000*load("validation")["ref"][:8*n], dtype=np.float32)
        model = Choice(net).eval()
        raw = torch.from_numpy(data["rx"])
        for x, y in zip(original.clean(raw), clean_static(raw)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        fp32, native_ms = eager(model, data)
        job["last_checkpoint"] = "native_fp32"
        torch.onnx.register_custom_op_symbolic("aten::asinh", lambda g, x: g.op("Asinh", x), 17)
        # Scope the lowering to export. The reference above uses unmodified code.
        with patch.object(original, "clean", clean_static):
            path = export_onnx(out, model, data)
        job["last_checkpoint"] = "onnx"
        ort, ms = onnx_cpu(path, data)
        rows = [compare("torch_fp32_reference", fp32, fp32, native_ms),
                compare("ort_fp32_vs_torch_fp32", ort, fp32, ms)]
        for row in rows:
            print(row, flush=True)
        report = csv_bytes(rows)
        atomic(out / "p11_control_fork.csv", report)
        if rows[-1]["qmax_mrad"] > .005:
            raise ValueError("static FP32 error exceeds 0.005 mrad")
        pack(out, path, data, fp32, done["job_id"] + " 4x7 head only, validation; no risk gate")
        atomic(out / "summary.json", encode(dict(job, status="passed", exit=0, output=digest(report))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trained", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parents", type=int, default=128)
    a = cli.parse_args()
    run(a.trained, a.out, a.parents)
