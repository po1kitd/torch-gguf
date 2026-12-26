"""GGUF file reader/writer for PyTorch tensors.

Implements the GGUF v3 container: header, typed metadata KV pairs,
tensor infos, alignment padding, tensor data. Supported tensor types:
F32, F16, BF16, the legacy block quants Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q8_1 (32 values/block), and the k-quants Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
Q8_K (256-value super-blocks, ggml layout).

All quantization/dequantization is vectorized over blocks with torch
tensor ops; there are no per-block or per-element Python loops.
"""
import struct

import torch

MAGIC = b"GGUF"
VERSION = 3
DEFAULT_ALIGNMENT = 32

# ggml_type enum values
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q5_0 = 6
GGML_Q5_1 = 7
GGML_Q8_0 = 8
GGML_Q8_1 = 9
GGML_Q2_K = 10
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_Q8_K = 15
GGML_BF16 = 30

TYPE_NAMES = {GGML_F32: "F32", GGML_F16: "F16", GGML_Q4_0: "Q4_0",
              GGML_Q4_1: "Q4_1", GGML_Q5_0: "Q5_0", GGML_Q5_1: "Q5_1",
              GGML_Q8_0: "Q8_0", GGML_Q8_1: "Q8_1", GGML_Q2_K: "Q2_K",
              GGML_Q3_K: "Q3_K", GGML_Q4_K: "Q4_K", GGML_Q5_K: "Q5_K",
              GGML_Q6_K: "Q6_K", GGML_Q8_K: "Q8_K", GGML_BF16: "BF16"}
NAME_TYPES = {v: k for k, v in TYPE_NAMES.items()}

# metadata value types
KV_UINT8, KV_INT8, KV_UINT16, KV_INT16, KV_UINT32, KV_INT32 = 0, 1, 2, 3, 4, 5
KV_FLOAT32, KV_BOOL, KV_STRING, KV_ARRAY = 6, 7, 8, 9
KV_UINT64, KV_INT64, KV_FLOAT64 = 10, 11, 12

_KV_FMT = {KV_UINT8: "<B", KV_INT8: "<b", KV_UINT16: "<H", KV_INT16: "<h",
           KV_UINT32: "<I", KV_INT32: "<i", KV_FLOAT32: "<f",
           KV_UINT64: "<Q", KV_INT64: "<q", KV_FLOAT64: "<d"}


def _pack_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_value(v):
    if isinstance(v, bool):
        return KV_BOOL, struct.pack("<B", 1 if v else 0)
    if isinstance(v, int):
        return KV_INT64, struct.pack("<q", v)
    if isinstance(v, float):
        return KV_FLOAT64, struct.pack("<d", v)
    if isinstance(v, str):
        return KV_STRING, _pack_string(v)
    if isinstance(v, (list, tuple)):
        if not v:
            raise ValueError("empty metadata array")
        elem_type, _ = _pack_kv_value(v[0])
        body = b"".join(_pack_kv_value(x)[1] for x in v)
        return KV_ARRAY, struct.pack("<IQ", elem_type, len(v)) + body
    raise TypeError(f"unsupported metadata value: {type(v)}")


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, fmt):
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return vals[0] if len(vals) == 1 else vals

    def bytes(self, n):
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def string(self):
        n = self.read("<Q")
        return self.bytes(n).decode("utf-8")

    def kv_value(self, vtype):
        if vtype == KV_BOOL:
            return bool(self.read("<B"))
        if vtype == KV_STRING:
            return self.string()
        if vtype == KV_ARRAY:
            elem_type = self.read("<I")
            count = self.read("<Q")
            return [self.kv_value(elem_type) for _ in range(count)]
        return self.read(_KV_FMT[vtype])


# --- vectorized block helpers ---

def _flat(t, block_elems, name):
    flat = t.detach().cpu().to(torch.float32).reshape(-1)
    if flat.numel() % block_elems:
        raise ValueError(
            f"{name} needs element count multiple of {block_elems}")
    return flat.reshape(-1, block_elems)


def _blocks(data, numel, block_elems, block_bytes):
    """Raw bytes -> uint8 tensor (n_blocks, block_bytes)."""
    if numel % block_elems:
        raise ValueError(
            f"element count {numel} not a multiple of {block_elems}")
    n = numel // block_elems * block_bytes
    raw = torch.frombuffer(bytearray(data[:n]), dtype=torch.uint8).clone()
    return raw.reshape(-1, block_bytes)


def _f16(blocks, offset):
    """f16 field at byte offset -> float32 (n_blocks,)."""
    field = blocks[:, offset:offset + 2].contiguous()
    return field.view(torch.float16).reshape(-1).to(torch.float32)


def _f32(blocks, offset):
    field = blocks[:, offset:offset + 4].contiguous()
    return field.view(torch.float32).reshape(-1)


def _put_f16(out, offset, values):
    """values float32 (n_blocks,) -> f16 bytes at offset."""
    packed = values.to(torch.float16).contiguous().view(torch.uint8)
    out[:, offset:offset + 2] = packed.reshape(-1, 2)


def _put_f32(out, offset, values):
    packed = values.to(torch.float32).contiguous().view(torch.uint8)
    out[:, offset:offset + 4] = packed.reshape(-1, 4)


def _round_f16(x):
    """Value as it will read back from its f16 storage."""
    return x.to(torch.float16).to(torch.float32)


def _safe(x):
    return torch.where(x == 0, torch.ones_like(x), x)


def _nibbles_pack(q):
    """Codes (n, 32) in 0..15 -> bytes (n, 16), low=first16, high=last16."""
    return (q[:, :16] | (q[:, 16:] << 4)).to(torch.uint8)


def _nibbles_unpack(qs):
    """Bytes (n, 16) int32 -> codes (n, 32)."""
    return torch.cat([qs & 0xF, qs >> 4], dim=1)


def _qh_pack(q):
    """Codes (n, 32) in 0..31 -> qh bytes (n, 4): uint32 LE,
    bit j is the 5th bit of value j."""
    bits = ((q >> 4) & 1).to(torch.int64)
    weights = (1 << torch.arange(32, dtype=torch.int64))
    word = (bits * weights).sum(dim=1).to(torch.int32)
    return word.contiguous().view(torch.uint8).reshape(-1, 4)


def _qh_unpack(qh):
    """qh bytes (n, 4) -> 5th bits (n, 32) in {0, 1}."""
    word = qh.contiguous().view(torch.int32).reshape(-1, 1).to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64)
    return ((word >> shifts) & 1).to(torch.int32)


# --- legacy 32-value blocks ---

def quantize_q8_0(t):
    """Blocks of 32, 34B: f16 d, int8 qs[32]; y = d*q."""
    blocks = _flat(t, 32, "Q8_0")
    d = _round_f16(blocks.abs().amax(dim=1) / 127.0)
    q = torch.round(blocks / _safe(d)[:, None]).clamp(-127, 127)
    out = torch.empty(len(blocks), 34, dtype=torch.uint8)
    _put_f16(out, 0, d)
    out[:, 2:] = q.to(torch.int8).view(torch.uint8)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q8_0(data, numel):
    blocks = _blocks(data, numel, 32, 34)
    d = _f16(blocks, 0)
    q = blocks[:, 2:].contiguous().view(torch.int8).to(torch.float32)
    return (q * d[:, None]).reshape(-1)


def quantize_q8_1(t):
    """Blocks of 32, 36B: f16 d, f16 s (cached d*sum(q)), int8 qs[32]."""
    blocks = _flat(t, 32, "Q8_1")
    d = _round_f16(blocks.abs().amax(dim=1) / 127.0)
    q = torch.round(blocks / _safe(d)[:, None]).clamp(-127, 127)
    out = torch.empty(len(blocks), 36, dtype=torch.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, d * q.sum(dim=1))
    out[:, 4:] = q.to(torch.int8).view(torch.uint8)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q8_1(data, numel):
    blocks = _blocks(data, numel, 32, 36)
    d = _f16(blocks, 0)
    q = blocks[:, 4:].contiguous().view(torch.int8).to(torch.float32)
    return (q * d[:, None]).reshape(-1)


def quantize_q4_0(t):
    """Blocks of 32, 18B: f16 d, qs[16] nibbles; y = d*(q-8)."""
    blocks = _flat(t, 32, "Q4_0")
    d = _round_f16(torch.maximum(blocks.amax(dim=1) / 7.0,
                                 -blocks.amin(dim=1) / 8.0))
    q = torch.round(blocks / _safe(d)[:, None] + 8).clamp(0, 15)
    out = torch.empty(len(blocks), 18, dtype=torch.uint8)
    _put_f16(out, 0, d)
    out[:, 2:] = _nibbles_pack(q.to(torch.int32))
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q4_0(data, numel):
    blocks = _blocks(data, numel, 32, 18)
    d = _f16(blocks, 0)
    q = _nibbles_unpack(blocks[:, 2:].to(torch.int32)).to(torch.float32)
    return ((q - 8) * d[:, None]).reshape(-1)


def _affine32(t, levels, name):
    """Per-block affine fit: returns (blocks, d, m, codes 0..levels-1)."""
    blocks = _flat(t, 32, name)
    lo = blocks.amin(dim=1)
    hi = blocks.amax(dim=1)
    d = _round_f16((hi - lo) / (levels - 1))
    m = _round_f16(lo)
    q = torch.round((blocks - m[:, None]) / _safe(d)[:, None])
    return blocks, d, m, q.clamp(0, levels - 1).to(torch.int32)


def quantize_q4_1(t):
    """Blocks of 32, 20B: f16 d, f16 m, qs[16] nibbles; y = d*q + m."""
    blocks, d, m, q = _affine32(t, 16, "Q4_1")
    out = torch.empty(len(blocks), 20, dtype=torch.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, m)
    out[:, 4:] = _nibbles_pack(q)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q4_1(data, numel):
    blocks = _blocks(data, numel, 32, 20)
    d, m = _f16(blocks, 0), _f16(blocks, 2)
    q = _nibbles_unpack(blocks[:, 4:].to(torch.int32)).to(torch.float32)
    return (q * d[:, None] + m[:, None]).reshape(-1)


def quantize_q5_0(t):
    """Blocks of 32, 22B: f16 d, qh[4], qs[16]; y = d*(q-16), q 0..31."""
    blocks = _flat(t, 32, "Q5_0")
    d = _round_f16(torch.maximum(blocks.amax(dim=1) / 15.0,
                                 -blocks.amin(dim=1) / 16.0))
    q = torch.round(blocks / _safe(d)[:, None] + 16).clamp(0, 31)
    q = q.to(torch.int32)
    out = torch.empty(len(blocks), 22, dtype=torch.uint8)
    _put_f16(out, 0, d)
    out[:, 2:6] = _qh_pack(q)
    out[:, 6:] = _nibbles_pack(q & 0xF)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q5_0(data, numel):
    blocks = _blocks(data, numel, 32, 22)
    d = _f16(blocks, 0)
    q = _nibbles_unpack(blocks[:, 6:].to(torch.int32))
    q = q + (_qh_unpack(blocks[:, 2:6]) << 4)
    return ((q.to(torch.float32) - 16) * d[:, None]).reshape(-1)


def quantize_q5_1(t):
    """Blocks of 32, 24B: f16 d, f16 m, qh[4], qs[16]; y = d*q + m."""
    blocks, d, m, q = _affine32(t, 32, "Q5_1")
    out = torch.empty(len(blocks), 24, dtype=torch.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, m)
    out[:, 4:8] = _qh_pack(q)
    out[:, 8:] = _nibbles_pack(q & 0xF)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q5_1(data, numel):
    blocks = _blocks(data, numel, 32, 24)
    d, m = _f16(blocks, 0), _f16(blocks, 2)
    q = _nibbles_unpack(blocks[:, 8:].to(torch.int32))
    q = q + (_qh_unpack(blocks[:, 4:8]) << 4)
    return (q.to(torch.float32) * d[:, None] + m[:, None]).reshape(-1)


# --- k-quants: 256-value super-blocks ---

def _pack_scale_min_k4(sc, m):
    """Scales/mins (n, 8) 6-bit each -> packed bytes (n, 12), ggml layout."""
    q = torch.empty(sc.shape[0], 12, dtype=torch.int32)
    q[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    q[:, 4:8] = m[:, 0:4] | ((m[:, 4:8] >> 4) << 6)
    q[:, 8:12] = (sc[:, 4:8] & 0xF) | ((m[:, 4:8] & 0xF) << 4)
    return q.to(torch.uint8)


def _unpack_scale_min_k4(scales):
    """Packed bytes (n, 12) -> (sc, m), each int32 (n, 8)."""
    q = scales.to(torch.int32)
    sc = torch.cat([q[:, 0:4] & 63,
                    (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)], dim=1)
    m = torch.cat([q[:, 4:8] & 63,
                   (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)], dim=1)
    return sc, m


def _k4_fit(t, levels, name):
    """Shared Q4_K/Q5_K fit: 8 sub-blocks of 32, 6-bit scales/mins.
    Returns (n, d, dmin, sc, m, codes (n, 8, 32))."""
    blocks = _flat(t, 256, name).reshape(-1, 8, 32)
    lo = blocks.amin(dim=2).clamp(max=0)
    hi = blocks.amax(dim=2)
    step = (hi - lo) / (levels - 1)
    d = _round_f16(step.amax(dim=1) / 63.0)
    dmin = _round_f16((-lo).amax(dim=1) / 63.0)
    sc = torch.round(step / _safe(d)[:, None]).clamp(0, 63)
    m = torch.round(-lo / _safe(dmin)[:, None]).clamp(0, 63)
    eff_step = _safe(d[:, None] * sc)
    codes = torch.round((blocks + (dmin[:, None] * m)[:, :, None])
                        / eff_step[:, :, None])
    codes = codes.clamp(0, levels - 1).to(torch.int32)
    return (len(blocks), d, dmin, sc.to(torch.int32), m.to(torch.int32),
            codes)


def _k4_qs_pack(codes):
    """Codes (n, 8, 32) low nibbles -> qs (n, 128): chunk k holds
    sub-block 2k in low nibbles, 2k+1 in high nibbles."""
    c = (codes & 0xF).reshape(-1, 4, 2, 32)
    return (c[:, :, 0] | (c[:, :, 1] << 4)).reshape(-1, 128).to(torch.uint8)


def _k4_qs_unpack(qs):
    """qs (n, 128) -> nibble codes (n, 8, 32)."""
    c = qs.to(torch.int32).reshape(-1, 4, 32)
    codes = torch.stack([c & 0xF, c >> 4], dim=2)
    return codes.reshape(-1, 8, 32)


def quantize_q4_k(t):
    """Super-blocks of 256, 144B: f16 d, f16 dmin, scales[12] (6-bit
    scales/mins, 8 sub-blocks of 32), qs[128] nibbles.
    y = d*sc*q - dmin*m."""
    n, d, dmin, sc, m, codes = _k4_fit(t, 16, "Q4_K")
    out = torch.empty(n, 144, dtype=torch.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, dmin)
    out[:, 4:16] = _pack_scale_min_k4(sc, m)
    out[:, 16:] = _k4_qs_pack(codes)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q4_k(data, numel):
    blocks = _blocks(data, numel, 256, 144)
    d, dmin = _f16(blocks, 0), _f16(blocks, 2)
    sc, m = _unpack_scale_min_k4(blocks[:, 4:16])
    codes = _k4_qs_unpack(blocks[:, 16:]).to(torch.float32)
    y = (d[:, None, None] * sc[:, :, None].float() * codes
         - dmin[:, None, None] * m[:, :, None].float())
    return y.reshape(-1)


def quantize_q5_k(t):
    """Super-blocks of 256, 176B: f16 d, f16 dmin, scales[12], qh[32],
    qs[128]. Like Q4_K with 5-bit codes: q = nibble + 16 if the qh
    bit (byte l, bit = sub-block j) is set."""
    n, d, dmin, sc, m, codes = _k4_fit(t, 32, "Q5_K")
    out = torch.empty(n, 176, dtype=torch.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, dmin)
    out[:, 4:16] = _pack_scale_min_k4(sc, m)
    high = (codes >> 4) & 1                       # (n, 8, 32) [j, l]
    weights = (1 << torch.arange(8, dtype=torch.int32))
    qh = (high * weights[None, :, None]).sum(dim=1)   # (n, 32) [l]
    out[:, 16:48] = qh.to(torch.uint8)
    out[:, 48:] = _k4_qs_pack(codes)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q5_k(data, numel):
    blocks = _blocks(data, numel, 256, 176)
    d, dmin = _f16(blocks, 0), _f16(blocks, 2)
    sc, m = _unpack_scale_min_k4(blocks[:, 4:16])
    codes = _k4_qs_unpack(blocks[:, 48:])
    qh = blocks[:, 16:48].to(torch.int32)          # (n, 32) [l]
    shifts = torch.arange(8, dtype=torch.int32)
    high = (qh[:, None, :] >> shifts[None, :, None]) & 1   # (n, 8, 32)
    codes = (codes + (high << 4)).to(torch.float32)
    y = (d[:, None, None] * sc[:, :, None].float() * codes
         - dmin[:, None, None] * m[:, :, None].float())
    return y.reshape(-1)


def quantize_q6_k(t):
    """Super-blocks of 256, 210B: ql[128] low 4 bits, qh[64] high
    2 bits, scales[16] int8 (sub-blocks of 16), f16 d.
    y = d*scale[j]*(q-32)."""
    blocks = _flat(t, 256, "Q6_K").reshape(-1, 16, 16)
    step = torch.maximum(blocks.amax(dim=2) / 31.0,
                         -blocks.amin(dim=2) / 32.0)
    d = _round_f16(step.amax(dim=1) / 127.0)
    sc = torch.round(step / _safe(d)[:, None]).clamp(1, 127)
    eff = _safe(d[:, None] * sc)
    codes = torch.round(blocks / eff[:, :, None] + 32).clamp(0, 63)
    codes = codes.to(torch.int32).reshape(-1, 2, 4, 32)  # [half, k, l]
    ql = ((codes[:, :, 0:2] & 0xF)
          | ((codes[:, :, 2:4] & 0xF) << 4)).reshape(-1, 128)
    weights = torch.tensor([1, 4, 16, 64], dtype=torch.int32)
    qh = (((codes >> 4) & 3) * weights[None, None, :, None]).sum(dim=2)
    out = torch.empty(len(blocks), 210, dtype=torch.uint8)
    out[:, 0:128] = ql.to(torch.uint8)
    out[:, 128:192] = qh.reshape(-1, 64).to(torch.uint8)
    out[:, 192:208] = sc.to(torch.int8).view(torch.uint8)
    _put_f16(out, 208, d)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q6_k(data, numel):
    blocks = _blocks(data, numel, 256, 210)
    ql = blocks[:, 0:128].to(torch.int32).reshape(-1, 2, 2, 32)
    qh = blocks[:, 128:192].to(torch.int32).reshape(-1, 2, 32)
    sc = blocks[:, 192:208].contiguous().view(torch.int8)
    d = _f16(blocks, 208)
    low = torch.cat([ql & 0xF, ql >> 4], dim=2)        # (n, 2, 4, 32) k
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    high = (qh[:, :, None, :] >> shifts[None, None, :, None]) & 3
    codes = (low | (high << 4)).reshape(-1, 16, 16).to(torch.float32)
    y = d[:, None, None] * sc.float()[:, :, None] * (codes - 32)
    return y.reshape(-1)


def quantize_q8_k(t):
    """Super-blocks of 256, 292B: f32 d, int8 qs[256],
    int16 bsums[16] (cached sums of each 16). y = d*q."""
    blocks = _flat(t, 256, "Q8_K")
    d = blocks.abs().amax(dim=1) / 127.0
    q = torch.round(blocks / _safe(d)[:, None]).clamp(-127, 127)
    bsums = q.reshape(-1, 16, 16).sum(dim=2).to(torch.int16)
    out = torch.empty(len(blocks), 292, dtype=torch.uint8)
    _put_f32(out, 0, d)
    out[:, 4:260] = q.to(torch.int8).view(torch.uint8)
    out[:, 260:] = bsums.contiguous().view(torch.uint8).reshape(-1, 32)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q8_k(data, numel):
    blocks = _blocks(data, numel, 256, 292)
    d = _f32(blocks, 0)
    q = blocks[:, 4:260].contiguous().view(torch.int8).to(torch.float32)
    return (q * d[:, None]).reshape(-1)


def quantize_q2_k(t):
    """Super-blocks of 256, 84B: scales[16] (low4=scale, high4=min,
    16 sub-blocks of 16), qs[64], f16 d, f16 dmin.
    y = d*sc*q - dmin*m, q 0..3."""
    blocks = _flat(t, 256, "Q2_K").reshape(-1, 16, 16)
    lo = blocks.amin(dim=2).clamp(max=0)
    hi = blocks.amax(dim=2)
    step = (hi - lo) / 3.0
    d = _round_f16(step.amax(dim=1) / 15.0)
    dmin = _round_f16((-lo).amax(dim=1) / 15.0)
    sc = torch.round(step / _safe(d)[:, None]).clamp(0, 15)
    m = torch.round(-lo / _safe(dmin)[:, None]).clamp(0, 15)
    eff = _safe(d[:, None] * sc)
    codes = torch.round((blocks + (dmin[:, None] * m)[:, :, None])
                        / eff[:, :, None]).clamp(0, 3).to(torch.int32)
    # codes [half, pass, group, l]; qs byte [half, group, l] packs passes
    codes = codes.reshape(-1, 2, 4, 2, 16)
    weights = torch.tensor([1, 4, 16, 64], dtype=torch.int32)
    qs = (codes * weights[None, None, :, None, None]).sum(dim=2)
    out = torch.empty(len(blocks), 84, dtype=torch.uint8)
    out[:, 0:16] = (sc.to(torch.int32)
                    | (m.to(torch.int32) << 4)).to(torch.uint8)
    out[:, 16:80] = qs.reshape(-1, 64).to(torch.uint8)
    _put_f16(out, 80, d)
    _put_f16(out, 82, dmin)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q2_k(data, numel):
    blocks = _blocks(data, numel, 256, 84)
    scales = blocks[:, 0:16].to(torch.int32).reshape(-1, 2, 4, 2)
    qs = blocks[:, 16:80].to(torch.int32).reshape(-1, 2, 2, 16)
    d, dmin = _f16(blocks, 80), _f16(blocks, 82)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    codes = (qs[:, :, None] >> shifts[None, None, :, None, None]) & 3
    # codes (n, half, pass, group, l); scales (n, half, pass, group)
    sc = (scales & 0xF).float()
    m = (scales >> 4).float()
    y = (d[:, None, None, None, None] * sc[:, :, :, :, None]
         * codes.float()
         - dmin[:, None, None, None, None] * m[:, :, :, :, None])
    return y.reshape(-1)


def _q3_scales_pack(s):
    """16 scale bytes (n, 16) in 0..63 -> packed scales (n, 12).
    Inverse of _q3_scales_unpack."""
    g = s.to(torch.int32).reshape(-1, 4, 4)      # [group, lane]
    b0 = (g[:, 0] & 0xF) | ((g[:, 2] & 0xF) << 4)
    b1 = (g[:, 1] & 0xF) | ((g[:, 3] & 0xF) << 4)
    tmp = (((g[:, 0] >> 4) & 3) | (((g[:, 1] >> 4) & 3) << 2)
           | (((g[:, 2] >> 4) & 3) << 4) | (((g[:, 3] >> 4) & 3) << 6))
    return torch.cat([b0, b1, tmp], dim=1).to(torch.uint8)


def _q3_scales_unpack(scales):
    """Packed scales (n, 12) -> 16 scale bytes (n, 16) in 0..63.
    Byte form of ggml's kmask unpacking."""
    q = scales.to(torch.int32)
    b0, b1, tmp = q[:, 0:4], q[:, 4:8], q[:, 8:12]
    return torch.cat([
        (b0 & 0xF) | ((tmp & 3) << 4),
        (b1 & 0xF) | (((tmp >> 2) & 3) << 4),
        ((b0 >> 4) & 0xF) | (((tmp >> 4) & 3) << 4),
        ((b1 >> 4) & 0xF) | (((tmp >> 6) & 3) << 4),
    ], dim=1)


def quantize_q3_k(t):
    """Super-blocks of 256, 110B: hmask[32], qs[64], scales[12],
    f16 d. Codes -4..3: low 2 bits in qs, hmask bit set iff code >= 0.
    y = d*(scale-32)*code, 16 sub-blocks of 16."""
    blocks = _flat(t, 256, "Q3_K").reshape(-1, 16, 16)
    # codes -4..3: step must cover hi/3 and -lo/4
    step = torch.maximum(blocks.amax(dim=2) / 3.0,
                         -blocks.amin(dim=2) / 4.0)
    d = _round_f16(step.amax(dim=1) / 31.0)
    factor = torch.round(step / _safe(d)[:, None]).clamp(1, 31)
    eff = _safe(d[:, None] * factor)
    codes = torch.round(blocks / eff[:, :, None]).clamp(-4, 3)
    codes = codes.to(torch.int32).reshape(-1, 2, 4, 2, 16)
    weights = torch.tensor([1, 4, 16, 64], dtype=torch.int32)
    qs = ((codes & 3) * weights[None, None, :, None, None]).sum(dim=2)
    # hmask byte [group, l], bit half*4+pass set iff code >= 0
    hbit = (codes >= 0).to(torch.int32)
    half_w = torch.tensor([1, 16], dtype=torch.int32)   # 2^(half*4)
    pass_w = torch.tensor([1, 2, 4, 8], dtype=torch.int32)
    hmask = (hbit * half_w[None, :, None, None, None]
             * pass_w[None, None, :, None, None]).sum(dim=(1, 2))
    out = torch.empty(len(blocks), 110, dtype=torch.uint8)
    out[:, 0:32] = hmask.reshape(-1, 32).to(torch.uint8)
    out[:, 32:96] = qs.reshape(-1, 64).to(torch.uint8)
    out[:, 96:108] = _q3_scales_pack(factor.to(torch.int32) + 32)
    _put_f16(out, 108, d)
    return bytes(out.reshape(-1).untyped_storage())


def dequantize_q3_k(data, numel):
    blocks = _blocks(data, numel, 256, 110)
    hmask = blocks[:, 0:32].to(torch.int32).reshape(-1, 2, 16)
    qs = blocks[:, 32:96].to(torch.int32).reshape(-1, 2, 2, 16)
    scale = _q3_scales_unpack(blocks[:, 96:108]).reshape(-1, 2, 4, 2)
    d = _f16(blocks, 108)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    low = (qs[:, :, None] >> shifts[None, None, :, None, None]) & 3
    # low (n, half, pass, group, l); hmask bit half*4+pass of byte
    # [group, l] -- the mask does not advance between halves.
    bit_shifts = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    hbit = (hmask[:, None, None]
            >> bit_shifts[None, :, :, None, None]) & 1
    codes = low - torch.where(hbit == 1, 0, 4)
    y = (d[:, None, None, None, None]
         * (scale.float() - 32)[:, :, :, :, None] * codes.float())
    return y.reshape(-1)


_QUANTIZERS = {
    GGML_Q4_0: quantize_q4_0, GGML_Q4_1: quantize_q4_1,
    GGML_Q5_0: quantize_q5_0, GGML_Q5_1: quantize_q5_1,
    GGML_Q8_0: quantize_q8_0, GGML_Q8_1: quantize_q8_1,
    GGML_Q2_K: quantize_q2_k, GGML_Q3_K: quantize_q3_k,
    GGML_Q4_K: quantize_q4_k, GGML_Q5_K: quantize_q5_k,
    GGML_Q6_K: quantize_q6_k, GGML_Q8_K: quantize_q8_k,
}
_DEQUANTIZERS = {
    GGML_Q4_0: dequantize_q4_0, GGML_Q4_1: dequantize_q4_1,
    GGML_Q5_0: dequantize_q5_0, GGML_Q5_1: dequantize_q5_1,
    GGML_Q8_0: dequantize_q8_0, GGML_Q8_1: dequantize_q8_1,
    GGML_Q2_K: dequantize_q2_k, GGML_Q3_K: dequantize_q3_k,
    GGML_Q4_K: dequantize_q4_k, GGML_Q5_K: dequantize_q5_k,
    GGML_Q6_K: dequantize_q6_k, GGML_Q8_K: dequantize_q8_k,
}


def tensor_to_bytes(t, ggml_type):
    t = t.detach().cpu().contiguous()
    if ggml_type == GGML_F32:
        return bytes(t.to(torch.float32).untyped_storage())
    if ggml_type == GGML_F16:
        return bytes(t.to(torch.float16).untyped_storage())
    if ggml_type == GGML_BF16:
        return bytes(t.to(torch.bfloat16).untyped_storage())
    if ggml_type in _QUANTIZERS:
        return _QUANTIZERS[ggml_type](t)
    raise ValueError(f"unsupported ggml type {ggml_type}")


def bytes_to_tensor(data, ggml_type, shape):
    numel = 1
    for d in shape:
        numel *= d
    if ggml_type == GGML_F32:
        t = torch.frombuffer(bytearray(data[:numel * 4]),
                             dtype=torch.float32).clone()
    elif ggml_type == GGML_F16:
        t = torch.frombuffer(bytearray(data[:numel * 2]),
                             dtype=torch.float16).clone().to(torch.float32)
    elif ggml_type == GGML_BF16:
        t = torch.frombuffer(bytearray(data[:numel * 2]),
                             dtype=torch.uint16).clone().view(torch.bfloat16)
        t = t.to(torch.float32)
    elif ggml_type in _DEQUANTIZERS:
        t = _DEQUANTIZERS[ggml_type](data, numel)
    else:
        raise ValueError(f"unsupported ggml type {ggml_type}")
    return t.reshape(shape)


def _align(n, alignment):
    return n + (alignment - n % alignment) % alignment


def save_gguf(path, tensors, metadata=None, quantize=None):
    """tensors: dict name -> torch.Tensor.
    quantize: dict name -> type name, one of F32, F16, BF16, Q4_0,
              Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K,
              Q6_K, Q8_K (default: keep float32/float16/bfloat16)."""
    metadata = dict(metadata or {})
    quantize = quantize or {}
    metadata.setdefault("general.architecture", "torch")
    metadata.setdefault("general.alignment", DEFAULT_ALIGNMENT)
    alignment = metadata["general.alignment"]
    if any(v not in ("F32", "F16", "BF16") for v in quantize.values()):
        metadata.setdefault("general.quantization_version", 2)

    items = []
    for name, t in tensors.items():
        if len(name.encode()) > 64:
            raise ValueError(f"tensor name over 64 bytes: {name}")
        type_name = quantize.get(name)
        if type_name is None:
            type_name = {torch.float32: "F32", torch.float16: "F16",
                         torch.bfloat16: "BF16"}.get(t.dtype, "F32")
        ggml_type = NAME_TYPES[type_name]
        items.append((name, t, ggml_type, tensor_to_bytes(t, ggml_type)))

    out = bytearray()
    out += MAGIC
    out += struct.pack("<IQQ", VERSION, len(items), len(metadata))
    for key, value in metadata.items():
        vtype, body = _pack_kv_value(value)
        out += _pack_string(key)
        out += struct.pack("<I", vtype)
        out += body

    offset = 0
    for name, t, ggml_type, data in items:
        out += _pack_string(name)
        dims = list(reversed(t.shape))  # ggml ne order
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", ggml_type, offset)
        offset = _align(offset + len(data), alignment)

    out += b"\x00" * (_align(len(out), alignment) - len(out))
    for name, t, ggml_type, data in items:
        out += data
        out += b"\x00" * (_align(len(data), alignment) - len(data))

    with open(path, "wb") as f:
        f.write(out)


def load_gguf(path):
    """Returns (tensors dict of float32, metadata dict)."""
    with open(path, "rb") as f:
        data = f.read()
    r = _Reader(data)
    if r.bytes(4) != MAGIC:
        raise ValueError("not a GGUF file")
    version = r.read("<I")
    if version != VERSION:
        raise ValueError(f"unsupported GGUF version {version}")
    tensor_count = r.read("<Q")
    kv_count = r.read("<Q")
    metadata = {}
    for _ in range(kv_count):
        key = r.string()
        vtype = r.read("<I")
        metadata[key] = r.kv_value(vtype)
    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)

    infos = []
    for _ in range(tensor_count):
        name = r.string()
        n_dims = r.read("<I")
        dims = [r.read("<Q") for _ in range(n_dims)]
        ggml_type = r.read("<I")
        offset = r.read("<Q")
        infos.append((name, list(reversed(dims)), ggml_type, offset))

    data_start = _align(r.pos, alignment)
    tensors = {}
    for name, shape, ggml_type, offset in infos:
        tensors[name] = bytes_to_tensor(
            data[data_start + offset:], ggml_type, shape)
    return tensors, metadata
