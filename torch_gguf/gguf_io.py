"""GGUF file reader/writer for PyTorch tensors.

Implements the GGUF v3 container: header, typed metadata KV pairs,
tensor infos, alignment padding, tensor data. Supported tensor types:
F32, F16, BF16, Q8_0, Q4_0 (block quantization, 32 values/block).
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
GGML_Q8_0 = 8
GGML_BF16 = 30

TYPE_NAMES = {GGML_F32: "F32", GGML_F16: "F16", GGML_Q4_0: "Q4_0",
              GGML_Q8_0: "Q8_0", GGML_BF16: "BF16"}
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


def quantize_q8_0(t):
    """float tensor -> bytes, blocks of 32: f16 scale + 32 int8."""
    flat = t.detach().to(torch.float32).reshape(-1)
    if flat.numel() % 32:
        raise ValueError("Q8_0 needs element count multiple of 32")
    blocks = flat.reshape(-1, 32)
    scale = blocks.abs().amax(dim=1) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.round(blocks / scale[:, None]).clamp(-127, 127).to(torch.int8)
    out = bytearray()
    for s, row in zip(scale.tolist(), q.tolist()):
        out += struct.pack("<e", s)
        out += struct.pack("<32b", *row)
    return bytes(out)


def dequantize_q8_0(data, numel):
    out = torch.empty(numel, dtype=torch.float32)
    for i in range(numel // 32):
        block = data[i * 34:(i + 1) * 34]
        scale = struct.unpack_from("<e", block, 0)[0]
        q = torch.tensor(struct.unpack_from("<32b", block, 2),
                         dtype=torch.float32)
        out[i * 32:(i + 1) * 32] = q * scale
    return out


def quantize_q4_0(t):
    """float tensor -> bytes, blocks of 32: f16 scale + 16 nibble bytes.
    value i = scale * (q_i - 8); low nibbles hold 0..15, high 16..31."""
    flat = t.detach().to(torch.float32).reshape(-1)
    if flat.numel() % 32:
        raise ValueError("Q4_0 needs element count multiple of 32")
    blocks = flat.reshape(-1, 32)
    amax = blocks.abs().amax(dim=1)
    scale = amax / 7.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.round(blocks / scale[:, None] + 8).clamp(0, 15).to(torch.uint8)
    out = bytearray()
    for s, row in zip(scale.tolist(), q.tolist()):
        out += struct.pack("<e", s)
        for j in range(16):
            out.append(row[j] | (row[j + 16] << 4))
    return bytes(out)


def dequantize_q4_0(data, numel):
    out = torch.empty(numel, dtype=torch.float32)
    for i in range(numel // 32):
        block = data[i * 18:(i + 1) * 18]
        scale = struct.unpack_from("<e", block, 0)[0]
        qs = [0] * 32
        for j in range(16):
            qs[j] = block[2 + j] & 0x0F
            qs[j + 16] = block[2 + j] >> 4
        out[i * 32:(i + 1) * 32] = (
            torch.tensor(qs, dtype=torch.float32) - 8) * scale
    return out


def tensor_to_bytes(t, ggml_type):
    t = t.detach().cpu().contiguous()
    if ggml_type == GGML_F32:
        return bytes(t.to(torch.float32).untyped_storage())
    if ggml_type == GGML_F16:
        return bytes(t.to(torch.float16).untyped_storage())
    if ggml_type == GGML_BF16:
        return bytes(t.to(torch.bfloat16).untyped_storage())
    if ggml_type == GGML_Q8_0:
        return quantize_q8_0(t)
    if ggml_type == GGML_Q4_0:
        return quantize_q4_0(t)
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
    elif ggml_type == GGML_Q8_0:
        t = dequantize_q8_0(data, numel)
    elif ggml_type == GGML_Q4_0:
        t = dequantize_q4_0(data, numel)
    else:
        raise ValueError(f"unsupported ggml type {ggml_type}")
    return t.reshape(shape)


def _align(n, alignment):
    return n + (alignment - n % alignment) % alignment


def save_gguf(path, tensors, metadata=None, quantize=None):
    """tensors: dict name -> torch.Tensor.
    quantize: dict name -> "Q8_0"/"Q4_0"/"F16"/"BF16"/"F32"
              (default: keep float32/float16/bfloat16 as-is)."""
    metadata = dict(metadata or {})
    quantize = quantize or {}
    metadata.setdefault("general.architecture", "torch")
    metadata.setdefault("general.alignment", DEFAULT_ALIGNMENT)
    alignment = metadata["general.alignment"]
    if any(v in ("Q8_0", "Q4_0") for v in quantize.values()):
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
