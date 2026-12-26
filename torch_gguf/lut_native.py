"""ctypes wrapper for the fused native LUT BitNet kernel.

Compiles native/lut_bitnet.c on first use (cc -O3 -march=native,
OpenMP if available) into a cache directory keyed by the source
hash, and exposes lut_matmul() with the same semantics as
BitLinearLUT(quantize_activations=True): per-token int8
activation quantization, 81-entry partial-sum tables per group
of 4, lookup + int32 accumulation fused in C so no gather
intermediate is materialized.

The packed weight is converted once per weight tensor into the
transposed base-3 index layout (prepare_idx, 0.25 byte/weight)
and cached; the packed tensor is assumed immutable between
calls (its _version is part of the cache key, so in-place
mutation invalidates the cache).
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

_lib = None
_idx_cache = {}


def _source_path():
    return os.path.join(os.path.dirname(__file__), "..", "native",
                        "lut_bitnet.c")


def _build():
    src = os.path.normpath(_source_path())
    if not os.path.exists(src):
        raise RuntimeError(f"native kernel source not found: {src}")
    with open(src, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(),
                             "torch_gguf_lut_native")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"_lut_bitnet_{digest}.so")
    if not os.path.exists(so_path):
        base = ["cc", "-O3", "-march=native", "-shared", "-fPIC",
                "-DLUT_BITNET_NO_MAIN", "-o", so_path + ".tmp", src,
                "-lm"]
        errors = []
        for extra in (["-fopenmp"], []):
            cmd = base[:1] + extra + base[1:]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                os.replace(so_path + ".tmp", so_path)
                break
            errors.append(f"$ {' '.join(cmd)}\n{proc.stdout}"
                          f"{proc.stderr}")
        else:
            raise RuntimeError(
                "failed to compile native LUT kernel:\n"
                + "\n".join(errors))
    lib = ctypes.CDLL(so_path)
    lib.lut_bitnet_prepare_idx.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.lut_bitnet_prepare_idx.restype = None
    lib.lut_bitnet_matmul_idx.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_int]
    lib.lut_bitnet_matmul_idx.restype = ctypes.c_int
    return lib


def _get_lib():
    global _lib
    if _lib is None:
        _lib = _build()
    return _lib


def prepare_idx(packed_weight):
    """packed uint8 [N, K/4] -> idx_t uint8 [K/4, N] base-3
    indices, the layout the native kernel streams."""
    lib = _get_lib()
    packed = packed_weight.detach().cpu().contiguous()
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError("packed_weight must be uint8 [N, K/4]")
    n, g = packed.shape
    idx_t = torch.empty(g, n, dtype=torch.uint8)
    lib.lut_bitnet_prepare_idx(packed.data_ptr(), idx_t.data_ptr(),
                               n, g)
    return idx_t


def _cached_idx(packed_weight):
    key = (packed_weight.data_ptr(), tuple(packed_weight.shape),
           getattr(packed_weight, "_version", 0))
    hit = _idx_cache.get(key)
    if hit is not None and hit[0] is packed_weight:
        return hit[1]
    idx_t = prepare_idx(packed_weight)
    if len(_idx_cache) >= 4:
        _idx_cache.clear()
    _idx_cache[key] = (packed_weight, idx_t)
    return idx_t


def lut_matmul_idx(x, idx_t, weight_scale, nthreads=0):
    """x float [M, K], idx_t from prepare_idx -> float [M, N].
    nthreads <= 0 uses the OpenMP default."""
    lib = _get_lib()
    x2 = x.detach().cpu().contiguous().float()
    if x2.dim() != 2:
        raise ValueError("x must be [M, K]")
    m, k = x2.shape
    g, n = idx_t.shape
    if k % 4 or g != k // 4:
        raise ValueError(f"K={k} incompatible with idx_t {idx_t.shape}")
    y = torch.empty(m, n, dtype=torch.float32)
    rc = lib.lut_bitnet_matmul_idx(
        x2.data_ptr(), idx_t.data_ptr(), y.data_ptr(), m, n, k,
        ctypes.c_float(float(weight_scale)), int(nthreads))
    if rc != 0:
        raise RuntimeError(f"lut_bitnet_matmul_idx failed rc={rc}")
    return y


def lut_matmul(x, packed_weight, weight_scale, nthreads=0):
    """x float [M, K], packed_weight uint8 [N, K/4] (2-bit
    ternary, code=value+1) -> float [M, N].

    Activations are quantized per token to int8 (absmax/127),
    matching BitLinearLUT(quantize_activations=True).  The
    packed->idx conversion is cached per weight tensor."""
    return lut_matmul_idx(x, _cached_idx(packed_weight),
                          weight_scale, nthreads=nthreads)
