"""Small direct neural controls for the external history-only panel."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .panel import cat
from .records import require, sha

MODELS = ("mlp", "gru", "transformer")
SEEDS = (5101, 5102, 5103)


class Forecast(nn.Module):
    def __init__(self, model, channels, n, width=32):
        super().__init__()
        self.model = model
        self.project = nn.Linear(channels, width)
        if model == "mlp":
            self.core = nn.Sequential(nn.Flatten(), nn.Linear(width*8, width), nn.GELU())
        elif model == "gru":
            self.core = nn.GRU(width, width, batch_first=True)
        elif model == "transformer":
            self.pos = nn.Parameter(torch.randn(1, 8, width)*.02)
            self.core = nn.TransformerEncoderLayer(width, 4, 64, dropout=0.,
                                                   activation="gelu", batch_first=True)
        else:
            raise ValueError(model)
        self.out = nn.Linear(width, n*10)

    def forward(self, x):
        x = self.project(x)
        if self.model == "gru":
            x = self.core(x)[0][:, -1]
        elif self.model == "transformer":
            # All tokens belong to the past at this cut. No teacher forcing.
            x = self.core(x+self.pos)[:, -1]
        else:
            x = self.core(x)
        return self.out(x).reshape(len(x), 10, -1)


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix+".tmp")
    writer(tmp)
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(rows, test, method, seed, steps, device, work, resume):
    """In the private work path only. Predictions require no validation responses."""
    x = cat(rows, "seq")
    y = cat(rows, "y")
    z = cat(test, "seq")
    batch_size = 64
    spec = dict(model=method, seed=seed, steps=steps, batch=batch_size,
                train=[(r.key, r.audit["prefix_sha256"], r.audit["target_sha256"]) for r in rows],
                code=digest(Path(__file__)), torch=str(torch.__version__),
                device=str(device), numpy=str(np.__version__))
    config = sha(json.dumps(spec, sort_keys=True).encode())
    folder = work / config
    folder.mkdir(parents=True, exist_ok=True)
    # Reuse one model across validation groups with identical training data.
    check = folder / "latest.pt"
    status = folder / "heartbeat.json"
    marker = folder / "done.json"
    stamp = dict(config=config, model=method, seed=seed, train_cuts=len(y), steps=steps)
    (folder / "config.json").write_text(json.dumps(spec), encoding="utf-8")
    torch.manual_seed(seed)
    net = Forecast(method, x.shape[-1], y.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    scale = x.std((0, 1))
    scale[scale < 1e-9] = 1.
    center = x.mean((0, 1))
    unit = max(np.mean(y*y)**.5, 1e-9)
    def array(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)
    xt = array((x-center)/scale)
    yt = array(y/unit)
    rng = torch.Generator().manual_seed(seed)
    # Sample independent of model initialization and accelerator.
    batches = torch.randint(len(x), (steps, batch_size), generator=rng).to(device)
    start, elapsed, peak = 0, 0., 0
    if check.exists():
        require(resume, "use --resume or a new work directory")
        if marker.exists():
            done = json.loads(marker.read_text(encoding="utf-8"))
            require(done["config"] == config and done["sha256"] == digest(check)
                    and done["step"] == steps and done["exit"] == 0, "checkpoint mismatch")
        state = torch.load(check, map_location=device, weights_only=True)
        require(state["config"] == config, "checkpoint version")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, elapsed, peak = state["step"], state["seconds"], state["peak"]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    for i in range(start, steps):
        ix = batches[i]
        opt.zero_grad(set_to_none=True)
        loss = (net(xt[ix])-yt[ix]).square().mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        if (i+1) % 250 == 0 or i+1 == steps:
            loss_value, norm = loss.item(), grad.item()
            require(np.isfinite([loss_value, norm]).all(), "non-finite learning")
            elapsed += time.perf_counter()-tick
            peak = max(peak, torch.cuda.max_memory_allocated() if device == "cuda" else 0)
            state = stamp | dict(step=i+1, net=net.state_dict(), opt=opt.state_dict(),
                                 seconds=elapsed, peak=peak, train_loss=loss_value, grad=norm)
            atomic(check, lambda path: torch.save(state, path))
            pulse = stamp | dict(step=i+1, time=time.time(), loss=loss_value, grad=norm)
            atomic(status, lambda path: path.write_text(json.dumps(pulse), encoding="utf-8"))
            tick = time.perf_counter()
    net.eval()
    with torch.no_grad():
        pred = net(array((z-center)/scale)).cpu().numpy().astype(float)*unit
    require(np.isfinite(pred).all() and len(pred) == len(z), "prediction failure")
    final = stamp | dict(step=steps, sha256=digest(check), exit=0)
    atomic(marker, lambda path: path.write_text(json.dumps(final), encoding="utf-8"))
    meta = stamp | dict(params=sum(p.numel() for p in net.parameters()), seconds=elapsed,
                        peak_bytes=peak, loss=state["train_loss"], grad=state["grad"],
                        prediction_sha256=sha(pred.tobytes()))
    return pred, meta
