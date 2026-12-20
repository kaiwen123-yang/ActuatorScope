"""P21 history-only identification. Run python -B tools/fork/p21_encoder.py for CPU checks."""
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .p15_world import Block
else:
    from p15_world import Block


KINDS = ("guided", "plain", "shift", "no_bias", "no_gate", "unprojected", "matched", "gru")
BIAS = ("guided", "shift", "no_gate", "unprojected")
GATE = ("guided", "shift", "no_bias", "unprojected")


def _gru_width(d, layers, ff):
    # Match the temporal stack alone. A GRU plus output projection costs
    # 3(2L-1)g^2 + (4d+6L)g + d parameters for hidden size g.
    target = layers * (4 * d * d + 2 * d * ff + 9 * d + ff)
    a, b = 3 * (2 * layers - 1), 4 * d + 6 * layers
    return max(1, round((math.sqrt(b * b + 4 * a * (target - d)) - b) / (2 * a)))


class Encoder(nn.Module):
    """Read arrived P15/P19 slots [B,240,8] and mechanism evidence [B,6,24].

    Keep info in float32 or higher even under autocast. Each entry is the
    squared whitened sensitivity over ten slots after nuisance projection.
    For 'unprojected' the caller supplies the pre-projection energies instead.
    All 240 slots precede the cut. Temporal mixing can use all sent commands.

    Returns attention [B,6,24] before gating, strength [B,6] and context
    [B,6,width] already scaled by strength. Use a zero-preserving correction
    head if an unidentifiable mechanism must leave its prior unchanged.
    """

    def __init__(self, kind="guided", width=96, layers=2, heads=4):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown encoder kind {kind!r}")
        if min(width, layers, heads) < 1 or width % heads:
            raise ValueError("positive sizes and width divisible by heads required")
        self.kind = kind
        self.register_buffer("scale", torch.tensor([3., 4., 1./12., .2, 250., 1., 2000., 1.]))
        self.input = nn.Linear(80 + 6, width)
        self.position = nn.Parameter(.025 * torch.randn(1, 24, width))
        self.norm = nn.LayerNorm(width)
        self.query = nn.Parameter(torch.randn(6, width))
        self.value = nn.Linear(width, width, bias=False)
        ff = round(8 * width / 3)
        if kind == "gru":
            hidden = _gru_width(width, layers, ff)
            self.blocks = nn.GRU(width, hidden, num_layers=layers, batch_first=True)
            self.compress = nn.Linear(hidden, width)
        else:
            self.blocks = nn.Sequential(*(Block(width, heads, ff) for _ in range(layers)))

    def forward(self, rx, info):
        if rx.ndim != 3 or rx.shape[1:] != (240, 8) or info.shape != (rx.shape[0], 6, 24):
            raise ValueError("expected rx[B,240,8] and info[B,6,24]")
        batch = rx.shape[0]
        rx = rx.float()
        valid = (rx[..., 4] == 0) & (rx[..., 3] >= 0)
        seen = torch.where(valid[..., None], rx, 0.)
        seq = torch.stack((rx[..., 0], seen[..., 1], seen[..., 2], seen[..., 5],
                           seen[..., 3], valid, seen[..., 6], seen[..., 7]), -1)
        history = (seq * self.scale).reshape(batch, 24, 80)
        active = valid.reshape(batch, 1, 24, 10).any(-1)
        if self.kind not in ("plain", "gru"):
            energy = torch.where(active, info.float(), 0.)
        # Reserve the same six input columns and RNG draws for every model.
        if self.kind == "matched":
            extra = torch.log1p(energy).transpose(1, 2) / 8.
        else:
            extra = history.new_zeros((batch, 24, 6))
        x = torch.cat((history, extra), -1).to(self.input.weight.dtype)
        h = self.input(x) + self.position
        if self.kind == "gru":
            h = self.compress(self.blocks(h)[0])
        else:
            h = self.blocks(h)
        h = self.norm(h)
        logits = F.linear(h, self.query).transpose(1, 2).float() * (h.shape[-1] ** -.5)
        if self.kind in BIAS or self.kind in GATE:
            # Fixed denominator preserves the loss of evidence under packet loss.
            mean = energy.mean(-1)
        if self.kind in BIAS:
            bias = torch.log1p(energy / (mean[..., None] + 1.e-6))
            if self.kind == "shift":
                bias = bias.roll(3, -1)
            logits = logits + bias
        if self.kind in GATE:
            evidence = torch.log1p(mean)
            strength = evidence / (1. + evidence)
        else:
            strength = active.any(-1).float().expand(-1, 6)
        # A finite sentinel followed by masking gives exactly zero on empty rows.
        attention = logits.masked_fill(~active, torch.finfo(logits.dtype).min).softmax(-1) * active
        pooled = attention.to(h.dtype) @ self.value(h)
        return dict(context=pooled * strength[..., None], attention=attention, strength=strength)


def _self_test():
    torch.set_num_threads(1)
    torch.manual_seed(211)
    rx = torch.randn(3, 240, 8)
    rx[..., 3] = .002
    rx[..., 4] = 0.
    rx[..., 6] = .0001
    rx[1, 10:20, 4] = 1.
    rx[1, 33::7, 3] = -1.
    rx[2, :, 4] = 1.
    missing = (rx[..., 4] != 0) | (rx[..., 3] < 0)
    dirty = rx.clone()
    for column in (1, 2, 5, 6, 7):
        dirty[..., column][missing] = torch.nan
    info = torch.rand(3, 6, 24)
    info[:, 0] = 0.
    info[0, 1, 4] = 1.e9
    info[1, :, 1] = 1.e9  # Entirely missing block, even for mechanism zero.

    def build(kind, d=96, layers=2):
        torch.manual_seed(212)
        return Encoder(kind, d, layers)

    def count(model):
        return sum(p.numel() for p in model.parameters())

    ref = build("guided")
    results = {}
    for kind in KINDS:
        model = build(kind)
        if kind != "gru":
            torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0., atol=0.)
        x = rx.clone().requires_grad_()
        out = model(x, info)
        for value in out.values():
            assert value.isfinite().all() and value[2].count_nonzero() == 0
        assert out["context"].shape == (3, 6, 96) and out["strength"].shape == (3, 6)
        assert out["attention"].shape == (3, 6, 24)
        assert out["attention"][1, :, 1].count_nonzero() == 0
        torch.testing.assert_close(out["attention"][:2].sum(-1), torch.ones(2, 6))
        if kind in GATE:
            assert out["context"][:, 0].count_nonzero() == out["strength"][:, 0].count_nonzero() == 0
        out["context"].square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert model.query.grad.abs().sum() > 0 and x.grad[1, 10:20, 0].abs().sum() > 0
        assert x.grad[..., 1:][missing].count_nonzero() == 0
        with torch.no_grad():
            clean = model(dirty, info)
            torch.testing.assert_close(out, clean, rtol=0., atol=0.)
            if kind in ("plain", "gru"):
                torch.testing.assert_close(out, model(rx, info * 0.))
            if kind == "matched":
                assert not torch.equal(out["context"], model(rx, info * 0.)["context"])
            results[kind] = clean

    guided, plain = results["guided"], results["plain"]
    torch.testing.assert_close(guided, results["unprojected"])
    torch.testing.assert_close(guided["attention"], results["no_gate"]["attention"])
    torch.testing.assert_close(guided["context"], results["no_gate"]["context"] * guided["strength"][..., None])
    torch.testing.assert_close(plain["attention"], results["no_bias"]["attention"])
    torch.testing.assert_close(plain["context"] * guided["strength"][..., None], results["no_bias"]["context"])
    e = info[0].mean(-1).log1p()
    torch.testing.assert_close(guided["strength"][0], e / (1. + e))
    factor = 1. + info[0] / (info[0].mean(-1, keepdim=True) + 1.e-6)
    for kind, shift in (("guided", 0), ("shift", 3)):
        expected = plain["attention"][0] * factor.roll(shift, -1)
        torch.testing.assert_close(results[kind]["attention"][0], expected / expected.sum(-1, keepdim=True))
    for d, layers in ((96, 2), (192, 4)):
        transformer = build("guided", d, layers)
        gru = build("gru", d, layers)
        assert abs(count(gru) / count(transformer) - 1.) < .01
        assert transformer(rx, info)["context"].shape == gru(rx, info)["context"].shape == (3, 6, d)
        print(f"{d} x {layers}  transformer={count(transformer)}  gru={count(gru)}")
    print(f"CPU checks passed for {len(KINDS)} variants")


if __name__ == "__main__":
    _self_test()
