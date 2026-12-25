"""BitNet b1.58 ternary weights {-1, 0, +1} for PyTorch.

Absmean ternarization with a straight-through estimator, so a
BitLinear trains end to end while its effective weights stay ternary.
Packed storage: 5 ternary values per byte (3**5 = 243 <= 256),
1.6 bits per weight.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def ternarize(w):
    """Returns (ternary {-1,0,1}, scale). w ~= ternary * scale."""
    scale = w.abs().mean().clamp(min=1e-5)
    q = torch.round(w / scale).clamp(-1, 1)
    return q, scale


class _TernarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        q, scale = ternarize(w)
        return q * scale

    @staticmethod
    def backward(ctx, grad):
        return grad


def ternarize_ste(w):
    return _TernarizeSTE.apply(w)


def quantize_activation_int8(x):
    """Per-token absmax int8 with STE, as in BitNet b1.58 (w1.58/a8)."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    q = torch.round(x / scale).clamp(-127, 127) * scale
    return x + (q - x).detach()


class BitLinear(nn.Linear):
    """nn.Linear drop-in with ternary effective weights.

    Training keeps full-precision latent weights; forward ternarizes
    them (absmean + STE) and optionally int8-quantizes activations.
    """

    def __init__(self, in_features, out_features, bias=False,
                 quantize_activations=True):
        super().__init__(in_features, out_features, bias=bias)
        self.quantize_activations = quantize_activations

    def effective_weight(self):
        return ternarize_ste(self.weight)

    def forward(self, x):
        if self.quantize_activations:
            x = quantize_activation_int8(x)
        return F.linear(x, self.effective_weight(), self.bias)

    @torch.no_grad()
    def ternary_state(self):
        """(packed uint8 tensor, scale, shape) for storage."""
        q, scale = ternarize(self.weight)
        return pack_ternary(q), float(scale), tuple(self.weight.shape)


def pack_ternary(q):
    """{-1,0,1} tensor -> uint8 tensor, 5 values per byte.
    Encoding: digit = value + 1 in {0,1,2}, base-3 little-endian."""
    flat = (q.detach().reshape(-1).to(torch.int64) + 1)
    pad = (-flat.numel()) % 5
    if pad:
        flat = F.pad(flat, (0, pad), value=1)  # pad with zeros (digit 1)
    groups = flat.reshape(-1, 5)
    powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int64,
                          device=flat.device)
    return (groups * powers).sum(dim=1).to(torch.uint8)


def unpack_ternary(packed, numel):
    """uint8 tensor -> {-1,0,1} float tensor of length numel."""
    vals = packed.to(torch.int64)
    digits = []
    for _ in range(5):
        digits.append(vals % 3)
        vals = vals // 3
    out = torch.stack(digits, dim=1).reshape(-1)[:numel]
    return (out - 1).to(torch.float32)
