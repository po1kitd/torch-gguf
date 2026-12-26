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


class BitLinearInt8(nn.Module):
    """Inference-only BitLinear with the ternary weight kept as int8.

    The weight buffer holds {-1, 0, +1} in int8 (1 byte/weight,
    half of fp16) instead of being expanded to float on every
    forward. Activations are quantized per token to int8 (absmax,
    as in BitNet b1.58 w1.58/a8), the matmul accumulates in int32
    via torch._int_mm when the shape allows, and the result is
    rescaled by act_scale * weight_scale.

    torch._int_mm requires M > 16 and K, N multiples of 8, so a
    small batch is zero-padded to 17 rows and sliced back; any
    other shape (or a backend without _int_mm) falls back to an
    int32 matmul. No gradients: convert a trained BitLinear with
    from_bitlinear() for deployment.
    """

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_int8",
            torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer(
            "bias", torch.zeros(out_features) if bias else None)

    @classmethod
    def from_ternary(cls, q, scale, bias=None):
        """q: {-1,0,1} tensor (out, in); scale: float."""
        out_features, in_features = q.shape
        layer = cls(in_features, out_features, bias=bias is not None)
        with torch.no_grad():
            layer.weight_int8.copy_(q.detach().to(torch.int8))
            layer.weight_scale.fill_(float(scale))
            if bias is not None:
                layer.bias.copy_(bias.detach().float())
        return layer

    @classmethod
    def from_float(cls, weight, bias=None):
        """Ternarize a float weight (absmean) into an int8 layer."""
        q, scale = ternarize(weight.detach())
        return cls.from_ternary(q, scale, bias=bias)

    @classmethod
    def from_bitlinear(cls, layer):
        """Convert a trained BitLinear, dropping the latent weights."""
        q, scale = ternarize(layer.weight.detach())
        return cls.from_ternary(q, scale, bias=layer.bias)

    def storage_bytes(self):
        """Weight storage: int8 vs fp16-expanded vs packed ternary."""
        n = self.weight_int8.numel()
        return {"int8": n, "fp16": 2 * n, "packed": (n + 4) // 5}

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")

    def forward(self, x):
        with torch.no_grad():
            shape = x.shape
            x2 = x.reshape(-1, self.in_features).float()
            act_scale = (x2.abs().amax(dim=-1, keepdim=True)
                         .clamp(min=1e-5) / 127.0)
            q = torch.round(x2 / act_scale).clamp(-127, 127)
            q = q.to(torch.int8)
            acc = None
            if self.in_features % 8 == 0 and self.out_features % 8 == 0:
                m = q.shape[0]
                qp = F.pad(q, (0, 0, 0, 17 - m)) if m <= 16 else q
                try:
                    acc = torch._int_mm(qp, self.weight_int8.t())[:m]
                except (RuntimeError, NotImplementedError):
                    acc = None
            if acc is None:
                acc = q.to(torch.int32) @ self.weight_int8.to(
                    torch.int32).t()
            y = acc.float() * (act_scale * self.weight_scale)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*shape[:-1], self.out_features)


def pack_ternary_2bit(w):
    """{-1,0,1} tensor -> uint8, 2 bits/element, 4 per byte.

    Code = value + 1 in {0,1,2}; element j of each group of 4
    along the last dim goes into bits 2j..2j+1 (little-endian),
    the I2_S / TQ2_0 layout. Last dim must be divisible by 4.
    """
    if w.shape[-1] % 4:
        raise ValueError("last dim must be divisible by 4")
    codes = (w.detach().to(torch.int64) + 1).reshape(
        *w.shape[:-1], -1, 4)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int64,
                          device=w.device)
    return (codes << shifts).sum(dim=-1).to(torch.uint8)


def unpack_ternary_2bit(packed):
    """uint8 packed by pack_ternary_2bit -> int8 {-1,0,1},
    last dim expanded 4x."""
    vals = packed.to(torch.int64).unsqueeze(-1)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int64,
                          device=packed.device)
    codes = (vals >> shifts) & 3
    return (codes.reshape(*packed.shape[:-1], -1) - 1).to(torch.int8)


class BitLinearLUT(nn.Module):
    """Inference-only BitLinear with a lookup-table matmul.

    T-MAC / bitnet.cpp TL-kernel style: the ternary weight is
    packed 2 bits/element (4 per byte, 0.25 byte/weight). Input
    activations are grouped by 4 along K; for each token and
    group a table of all 3**4 = 81 partial sums
    sum_j w_j * x_j (w_j in {-1,0,1}) is precomputed, and each
    output is a gather of one table entry per group (indexed by
    the base-3 number of the group's 4 codes) summed over
    groups. No multiplication by weights at all -- the table
    build is the only place activation values meet coefficients,
    and in a native kernel even that is adds/subs only.

    This pure-torch version keeps activations float (optionally
    per-token int8-quantized first, like BitLinearInt8);
    production LUT kernels use int8 activations and SIMD table
    lookups, which is where the speed comes from. Expect this
    reference implementation to lose to BLAS/int8 matmul -- it
    exists to pin down the method and the storage size.

    in_features must be divisible by 4. No gradients: convert a
    trained BitLinear with from_bitlinear() for deployment.
    """

    def __init__(self, in_features, out_features, bias=False,
                 quantize_activations=False):
        super().__init__()
        if in_features % 4:
            raise ValueError("in_features must be divisible by 4")
        self.in_features = in_features
        self.out_features = out_features
        self.quantize_activations = quantize_activations
        groups = in_features // 4
        self.register_buffer(
            "weight_packed",
            torch.zeros(out_features, groups, dtype=torch.uint8))
        # Base-3 index (0..80) of each group's 4 codes, derived
        # from weight_packed; int8 so it costs no more than the
        # packed weight itself (0.25 byte/weight).
        self.register_buffer(
            "idx", torch.zeros(out_features, groups, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer(
            "bias", torch.zeros(out_features) if bias else None)
        # combos[c, j] = coefficient of x_j for table entry c,
        # where c = sum_j code_j * 3**j and code_j = w_j + 1.
        c = torch.arange(81)
        powers = torch.tensor([1, 3, 9, 27])
        combos = ((c.unsqueeze(1) // powers) % 3 - 1).float()
        self.register_buffer("combos", combos, persistent=False)

    @classmethod
    def from_ternary(cls, q, scale, bias=None,
                    quantize_activations=False):
        """q: {-1,0,1} tensor (out, in); scale: float."""
        out_features, in_features = q.shape
        layer = cls(in_features, out_features, bias=bias is not None,
                    quantize_activations=quantize_activations)
        with torch.no_grad():
            packed = pack_ternary_2bit(q)
            layer.weight_packed.copy_(packed)
            codes = (unpack_ternary_2bit(packed).to(torch.int64) + 1)
            codes = codes.reshape(out_features, -1, 4)
            powers = torch.tensor([1, 3, 9, 27], dtype=torch.int64)
            layer.idx.copy_((codes * powers).sum(dim=-1)
                            .to(torch.int8))
            layer.weight_scale.fill_(float(scale))
            if bias is not None:
                layer.bias.copy_(bias.detach().float())
        return layer

    @classmethod
    def from_float(cls, weight, bias=None, quantize_activations=False):
        """Ternarize a float weight (absmean) into a LUT layer."""
        q, scale = ternarize(weight.detach())
        return cls.from_ternary(
            q, scale, bias=bias,
            quantize_activations=quantize_activations)

    @classmethod
    def from_bitlinear(cls, layer, quantize_activations=False):
        """Convert a trained BitLinear, dropping the latent weights."""
        q, scale = ternarize(layer.weight.detach())
        return cls.from_ternary(
            q, scale, bias=layer.bias,
            quantize_activations=quantize_activations)

    def storage_bytes(self):
        """Weight storage: LUT packed+idx vs int8 vs fp16 vs
        5-values-per-byte packed ternary."""
        n = self.in_features * self.out_features
        return {"lut_packed": self.weight_packed.numel(),
                "lut_idx": self.idx.numel(),
                "lut_total": self.weight_packed.numel()
                + self.idx.numel(),
                "int8": n, "fp16": 2 * n, "packed": (n + 4) // 5}

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")

    def forward(self, x):
        with torch.no_grad():
            shape = x.shape
            x2 = x.reshape(-1, self.in_features).float()
            if self.quantize_activations:
                x2 = quantize_activation_int8(x2)
            m = x2.shape[0]
            groups = self.in_features // 4
            idx = self.idx.long()  # (N, G)
            # Bound the (chunk, N, G) gather intermediate.
            chunk = max(1, (1 << 24) // (self.out_features * groups))
            outs = []
            for s in range(0, m, chunk):
                xc = x2[s:s + chunk].reshape(-1, groups, 4)
                # table[m, g, c] = sum_j combos[c, j] * x[m, g, j]
                table = torch.einsum("mgj,cj->mgc", xc, self.combos)
                gathered = table.unsqueeze(1).expand(
                    -1, self.out_features, groups, 81).gather(
                    3, idx.view(1, self.out_features, groups, 1)
                    .expand(xc.shape[0], -1, -1, -1))
                outs.append(gathered.squeeze(3).sum(dim=2))
            y = torch.cat(outs, dim=0) * self.weight_scale
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*shape[:-1], self.out_features)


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
