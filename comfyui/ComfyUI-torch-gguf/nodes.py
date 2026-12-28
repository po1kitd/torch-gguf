"""ComfyUI custom nodes: load GGUF diffusion models with torch-gguf.

TorchGGUFUNETLoader is the UNETLoader/UnetLoaderGGUF equivalent: it
dequantizes the whole GGUF to a chosen dtype with torch-gguf and
hands the plain state dict to comfy.sd.load_diffusion_model_state_dict.

That is deliberately different from city96's ComfyUI-GGUF, which keeps
weights quantized and dequantizes lazily inside custom ops. Here the
model lives in RAM/VRAM at the chosen dtype (bf16 = 2 bytes/weight,
fp8 = 1 byte/weight), so a 32B model at bf16 needs ~64GB and will not
fit a 12GB card; fp8 (~32GB) still will not. A 6B model (z-image) is
~12GB at bf16 (borderline on 12GB VRAM, ComfyUI offload helps) and
~6GB at fp8. The point of this node is measuring exactly that
trade-off against ComfyUI-GGUF: load time, VRAM, speed, quality.

Key names: diffusion GGUFs made for ComfyUI (city96's converter)
keep ComfyUI's original tensor names, so no arch-specific remapping
is needed for flux / z-image (lumina2). Two fixups mirror city96's
loader:
  - a leading "model.diffusion_model." prefix is stripped when every
    tensor carries it (checkpoint-style GGUFs);
  - "comfy.gguf.orig_shape.<name>" metadata reshapes flattened
    tensors back (SD1/SDXL converter flattening).
Text-encoder GGUFs (llama.cpp naming) are NOT handled here; use
ComfyUI-GGUF's CLIP loaders for those.
"""
import logging
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

log = logging.getLogger("ComfyUI-torch-gguf")

# torch_gguf import: bundled copy next to this file first (Tae's
# layout: custom_nodes/ComfyUI-torch-gguf/torch_gguf/), then an
# installed package, then the repo layout (../../torch_gguf).
try:
    from .torch_gguf import (load_gguf, read_gguf_info, load_gguf_raw,
                            dequantize_raw)
except ImportError:
    try:
        from torch_gguf import (load_gguf, read_gguf_info, load_gguf_raw,
                            dequantize_raw)
    except ImportError:
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        from torch_gguf import (load_gguf, read_gguf_info, load_gguf_raw,
                            dequantize_raw)

# folder_paths / comfy.sd exist only inside ComfyUI. Import lazily so
# the module (and its pure helpers) can be unit-tested outside it.
try:
    import folder_paths
except ImportError:  # pragma: no cover - exercised via mocks in tests
    folder_paths = None

FOLDER_KEYS = ("unet_gguf", "diffusion_models", "unet")

# weight_dtype choice -> (torch dtype, fp8_optimizations flag).
# "default" dequantizes to bf16: GGUF has no single native dtype, and
# bf16 is what these models were trained in. fp8 options mirror core
# UNETLoader; fp8_e4m3fn_fast additionally sets ComfyUI's
# fp8_optimizations model option (no speedup on pre-Ada cards, but
# the storage saving applies).
WEIGHT_DTYPES = {
    "default": (torch.bfloat16, False),
    "bf16": (torch.bfloat16, False),
    "fp16": (torch.float16, False),
    "fp32": (torch.float32, False),
    "fp8_e4m3fn": (getattr(torch, "float8_e4m3fn", None), False),
    "fp8_e4m3fn_fast": (getattr(torch, "float8_e4m3fn", None), True),
    "fp8_e5m2": (getattr(torch, "float8_e5m2", None), False),
    # "lazy": keep weights quantized, dequantize per layer in
    # forward (see LazyOps below). Memory = quantized size + the
    # largest layer dequantized; speed pays dequantization every
    # step (mitigated by a one-entry per-layer cache).
    "lazy": (None, False),
}


class QuantizedTensor(torch.Tensor):
    """uint8 quantized bytes wearing the dequantized shape.

    ComfyUI's model detection reads .shape/.dtype from the state
    dict, so shape reports the original tensor shape while the
    storage stays quantized. Plain attribute on the layer, not a
    Parameter (Parameter() would drop the subclass attributes);
    LazyLayer dequantizes on the input's device in forward.
    Original implementation; mechanism inspired by city96's
    ComfyUI-GGUF, no code copied.
    """

    @staticmethod
    def __new__(cls, data, shape, ggml_type):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._orig_shape = tuple(shape)
        t.ggml_type = ggml_type
        return t

    @property
    def shape(self):
        return torch.Size(self._orig_shape)

    def size(self, dim=None):
        if dim is None:
            return torch.Size(self._orig_shape)
        return self._orig_shape[dim]

    def dim(self):
        return len(self._orig_shape)

    def dequantize(self, dtype=None, device=None):
        # Send the quantized bytes (~0.56 B/param for Q4_K_M) to
        # the target device first and dequantize there. The old
        # path dequantized on CPU and shipped bf16 (2 B/param)
        # every layer every step -- the main reason lazy mode
        # lost ~10x to ComfyUI-GGUF on a 3060 (2026-12-28).
        entry = {"data": torch.Tensor(self), "type": self.ggml_type,
                 "shape": list(self._orig_shape)}
        return dequantize_raw(entry, dtype=dtype, device=device)



class DequantCache:
    """Byte-budgeted LRU cache of dequantized weights.

    The old per-layer one-entry cache retained every layer after
    the first step, i.e. the whole model dequantized -- defeating
    lazy mode's memory point. This cache is shared across layers
    and evicts least-recently-used entries over budget_bytes.
    budget_bytes=0 disables caching. Thread-safe (prefetch)."""

    def __init__(self, budget_bytes=512 * 2**20):
        self.budget_bytes = int(budget_bytes)
        self._entries = OrderedDict()
        self._freq = {}  # access counts for admission control
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0

    @staticmethod
    def _size(t):
        return t.numel() * t.element_size()

    def get(self, key):
        with self._lock:
            self._freq[key] = self._freq.get(key, 0) + 1
            t = self._entries.get(key)
            if t is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return t

    def put(self, key, t):
        if self.budget_bytes <= 0:
            return
        size = self._size(t)
        if size > self.budget_bytes:
            return  # single layer larger than budget: never cache
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= self._size(old)
            # Admission control: a diffusion step scans layers in
            # the same order every time, so plain LRU with a budget
            # smaller than the stack scores 0 hits (each admission
            # evicts the entry needed furthest in the future --
            # which is the next step's first). Only evict when the
            # newcomer is accessed more often than the LRU victim;
            # in steady state this pins a budget-sized subset and
            # hits on it every step.
            while self._bytes + size > self.budget_bytes \
                    and self._entries:
                victim_key = next(iter(self._entries))
                if self._freq.get(key, 0) <= \
                        self._freq.get(victim_key, 0):
                    return
                evicted = self._entries.pop(victim_key)
                self._bytes -= self._size(evicted)
                self.evictions += 1
            self._entries[key] = t
            self._bytes += size

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._freq.clear()
            self._bytes = 0

    @property
    def bytes_used(self):
        with self._lock:
            return self._bytes

    def __len__(self):
        with self._lock:
            return len(self._entries)


class _Prefetcher:
    """Dequantize upcoming layers on one background thread.

    Layers register in load order, which approximates execution
    order in diffusion models. When a layer runs, the next
    `lookahead` registered layers are submitted; their _dequant
    then finds the result in the shared cache (or waits on the
    future via the cache put). Optional and off by default:
    on CPU-only runs it competes for cores with compute."""

    def __init__(self, lookahead=2):
        self.lookahead = lookahead
        self.layers = []
        self._executor = None
        self._submitted = set()
        self._lock = threading.Lock()

    def register(self, layer):
        with self._lock:
            if layer not in self.layers:
                layer._prefetch_index = len(self.layers)
                self.layers.append(layer)

    def trigger(self, layer, dtype, device):
        if self.lookahead <= 0:
            return
        idx = getattr(layer, "_prefetch_index", None)
        if idx is None:
            return
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="gguf-prefetch")
            todo = []
            for nxt in self.layers[idx + 1: idx + 1 + self.lookahead]:
                key = id(nxt)
                if key not in self._submitted:
                    self._submitted.add(key)
                    todo.append(nxt)
        for nxt in todo:
            self._executor.submit(nxt._prefetch_dequant, dtype, device)

    def reset_step(self):
        with self._lock:
            self._submitted.clear()

    def shutdown(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

def make_lazy_ops(comfy_ops, cache=None, prefetch_lookahead=0):
    """Build a comfy.ops.manual_cast subclass whose layers
    dequantize QuantizedTensor weights per forward.

    comfy_ops is comfy.ops inside ComfyUI; tests pass a mock with
    manual_cast Linear/Conv2d/Embedding/LayerNorm/GroupNorm.
    """
    manual_cast = comfy_ops.manual_cast

    shared_cache = cache if cache is not None else DequantCache()
    prefetcher = _Prefetcher(prefetch_lookahead) \
        if prefetch_lookahead > 0 else None

    class LazyLayer:
        cache_enabled = True
        _dequant_cache = None
        _shared_cache = shared_cache
        _prefetcher = prefetcher

        def _load_from_state_dict(self, state_dict, prefix, *args,
                                  **kwargs):
            # Take weight/bias out ourselves: quantized bytes cannot
            # copy_ into a float Parameter of the original shape.
            for attr in ("weight", "bias"):
                key = prefix + attr
                if key in state_dict:
                    value = state_dict.pop(key)
                    if isinstance(value, QuantizedTensor):
                        # Not a Parameter: nn.Module would reject a
                        # plain tensor for a registered parameter.
                        self._parameters.pop(attr, None)
                        object.__setattr__(self, attr, value)
                        if self._prefetcher is not None:
                            self._prefetcher.register(self)
                    elif value is not None:
                        setattr(self, attr, torch.nn.Parameter(
                            value, requires_grad=False))
            # Anything else (buffers) goes through the normal path.
            if state_dict:
                super()._load_from_state_dict(
                    state_dict, prefix, *args, **kwargs)

        def _dequant(self, t, dtype, device):
            if not isinstance(t, QuantizedTensor):
                out = t
                if device is not None:
                    out = out.to(device)
                if dtype is not None and out.dtype != dtype:
                    out = out.to(dtype)
                return out
            wf = getattr(self, "weight_function", None)
            key = (id(t), dtype, str(device), id(wf))
            if self._prefetcher is not None:
                self._prefetcher.trigger(self, dtype, device)
            if self.cache_enabled:
                hit = self._shared_cache.get(key)
                if hit is not None:
                    self._dequant_cache = (key, hit)
                    return hit
            out = t.dequantize(dtype=dtype, device=device)
            if wf is not None:
                out = wf(out)
            if self.cache_enabled:
                self._shared_cache.put(key, out)
                self._dequant_cache = (key, out)
            return out

        def _prefetch_dequant(self, dtype, device):
            t = getattr(self, "weight", None)
            if isinstance(t, QuantizedTensor):
                try:
                    self._dequant(t, dtype, device)
                except Exception:
                    log.exception("torch-gguf prefetch failed")

        def cast_bias_weight(self, input=None, dtype=None, device=None,
                             bias_dtype=None, **kwargs):
            if device is None and input is not None:
                device = input.device
            if dtype is None and input is not None:
                dtype = input.dtype
            weight = self._dequant(self.weight, dtype, device) \
                if getattr(self, "weight", None) is not None else None
            bias = None
            if getattr(self, "bias", None) is not None:
                bias = self._dequant(self.bias, bias_dtype or dtype,
                                     device)
                bf = getattr(self, "bias_function", None)
                if bf is not None:
                    bias = bf(bias)
            return weight, bias

        def clear_dequant_cache(self):
            self._dequant_cache = None
            self._shared_cache.clear()
            if self._prefetcher is not None:
                self._prefetcher.reset_step()

    class LazyOps(manual_cast):
        """manual_cast ops with per-layer lazy dequantization."""

        class Linear(LazyLayer, manual_cast.Linear):
            pass

        class Conv2d(LazyLayer, manual_cast.Conv2d):
            pass

        class Embedding(LazyLayer, manual_cast.Embedding):
            def forward(self, input):
                weight, _ = self.cast_bias_weight(
                    input, dtype=getattr(self, "weight", None) is not None
                    and torch.bfloat16 or None)
                return torch.nn.functional.embedding(
                    input, weight, self.padding_idx, self.max_norm,
                    self.norm_type, self.scale_grad_by_freq,
                    self.sparse)

        class LayerNorm(LazyLayer, manual_cast.LayerNorm):
            pass

        class GroupNorm(LazyLayer, manual_cast.GroupNorm):
            pass

        @staticmethod
        def clear_caches(model):
            for module in model.modules():
                if isinstance(module, LazyLayer):
                    module.clear_dequant_cache()

    return LazyOps


def _gguf_filenames():
    """Union of .gguf files across the known model folders."""
    names = []
    if folder_paths is None:
        return names
    for key in FOLDER_KEYS:
        try:
            for name in folder_paths.get_filename_list(key):
                if name.lower().endswith(".gguf") and name not in names:
                    names.append(name)
        except Exception:
            continue  # folder key not registered in this ComfyUI
    return sorted(names)


def _resolve_path(unet_name):
    if os.path.isfile(unet_name):
        return unet_name
    if folder_paths is not None:
        for key in FOLDER_KEYS:
            try:
                path = folder_paths.get_full_path(key, unet_name)
            except Exception:
                path = None
            if path and os.path.isfile(path):
                return path
    raise FileNotFoundError(
        f"GGUF file not found in {FOLDER_KEYS}: {unet_name}")


def remap_state_dict(sd, metadata):
    """city96-compatible fixups; see module docstring."""
    prefix = "model.diffusion_model."
    if sd and all(k.startswith(prefix) for k in sd):
        sd = {k[len(prefix):]: v for k, v in sd.items()}
    for key, value in (metadata or {}).items():
        if key.startswith("comfy.gguf.orig_shape."):
            name = key[len("comfy.gguf.orig_shape."):]
            if name in sd and isinstance(value, (list, tuple)):
                if isinstance(sd[name], QuantizedTensor):
                    sd[name] = QuantizedTensor(
                        torch.Tensor(sd[name]), list(value),
                        sd[name].ggml_type)
                else:
                    sd[name] = sd[name].reshape(list(value))
    return sd


def load_model(path, weight_dtype="default", lazy_cache_mb=512,
               lazy_prefetch=False):
    """Dequantize (or keep quantized for "lazy") + build a MODEL."""
    import comfy.sd  # only available inside ComfyUI

    if weight_dtype == "lazy":
        import comfy.ops
        raw, metadata = load_gguf_raw(path)
        sd = {}
        for name, entry in raw.items():
            if entry["type_name"] in ("F32", "F16", "BF16") \
                    or len(entry["shape"]) <= 1:
                # Small/plain tensors dequantize now; norms and
                # biases are tiny and some ops reject quantized 1D.
                sd[name] = dequantize_raw(entry, dtype=torch.bfloat16)
            else:
                sd[name] = QuantizedTensor(
                    entry["data"], entry["shape"], entry["type"])
        sd = remap_state_dict(sd, metadata)
        qbytes = sum(torch.Tensor(v).numel() for v in sd.values()
                     if isinstance(v, QuantizedTensor))
        plain_bytes = sum(v.numel() * v.element_size()
                          for v in sd.values()
                          if not isinstance(v, QuantizedTensor))
        log.info("torch-gguf lazy: %s -> %d tensors, %.2f GiB "
                 "quantized", os.path.basename(path), len(sd),
                 qbytes / 2**30)
        cache = DequantCache(int(lazy_cache_mb) * 2**20)
        model_options = {"custom_operations": make_lazy_ops(
            comfy.ops, cache=cache,
            prefetch_lookahead=2 if lazy_prefetch else 0)}
        log.info("torch-gguf lazy cache budget %d MiB, prefetch %s",
                 lazy_cache_mb, lazy_prefetch)
        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options=model_options)
        if model is None:
            raise RuntimeError(
                "ComfyUI could not detect a diffusion model from "
                f"this GGUF (architecture="
                f"{metadata.get('general.architecture')!r})")
        # Size declaration: lazy weights are plain attributes,
        # not Parameters, so ComfyUI's parameter-based size
        # accounting cannot see them; the memory manager then
        # treats the diffusion model as tiny, may not offload
        # the text encoder/VAE, and (with dynamic VRAM) sizes
        # the model's VBAR from model_size() -- a likely
        # contributor to the VBAR OOM seen 2026-12-28.
        # ModelPatcher caches its size in .size (0 = recalc);
        # declare quantized bytes + plain tensors + the
        # dequant cache budget, which is what lazy mode can
        # actually occupy on the GPU.
        declared = qbytes + plain_bytes + cache.budget_bytes
        try:
            model.size = declared
            log.info("torch-gguf lazy: declared model size "
                     "%.2f GiB (quantized %.2f + plain %.2f + "
                     "cache %.2f)", declared / 2**30,
                     qbytes / 2**30, plain_bytes / 2**30,
                     cache.budget_bytes / 2**30)
        except Exception:
            log.exception("torch-gguf: could not declare model "
                          "size; ComfyUI may under-account VRAM")
        return model

    dtype, fp8_opt = WEIGHT_DTYPES[weight_dtype]
    if dtype is None:
        raise RuntimeError(
            f"this torch build has no dtype for {weight_dtype}")
    sd, metadata = load_gguf(path, dtype=dtype)
    # 1D tensors (norms/biases) in fp8 lose too much and some ops
    # reject them; city96 likewise dequantizes 1D BF16 to float32.
    # Keep small tensors at bf16 minimum.
    if dtype in (getattr(torch, "float8_e4m3fn", None),
                 getattr(torch, "float8_e5m2", None)):
        for k, v in sd.items():
            if v.ndim <= 1:
                sd[k] = v.to(torch.bfloat16)
    sd = remap_state_dict(sd, metadata)
    nbytes = sum(v.numel() * v.element_size() for v in sd.values())
    log.info("torch-gguf: %s -> %d tensors, %.2f GiB at %s",
             os.path.basename(path), len(sd), nbytes / 2**30, dtype)
    model_options = {}
    if fp8_opt:
        model_options["fp8_optimizations"] = True
    # comfy.sd.load_diffusion_model_state_dict(sd, model_options={})
    # is the same entry point core UNETLoader and city96 use.
    try:
        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options=model_options)
    except TypeError:
        model = comfy.sd.load_diffusion_model_state_dict(sd)
    if model is None:
        raise RuntimeError(
            "ComfyUI could not detect a diffusion model from this "
            f"GGUF (architecture={metadata.get('general.architecture')!r}, "
            f"{len(sd)} tensors); is it a diffusion model, not a "
            "text encoder?")
    return model


class TorchGGUFUNETLoader:
    """Load a GGUF diffusion model, fully dequantized by torch-gguf."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_name": (_gguf_filenames(),),
            "weight_dtype": (list(WEIGHT_DTYPES), {"default": "default"}),
        }, "optional": {
            "lazy_cache_mb": ("INT", {"default": 512, "min": 0,
                                      "max": 65536}),
            "lazy_prefetch": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders"

    def load_unet(self, unet_name, weight_dtype="default",
                  lazy_cache_mb=512, lazy_prefetch=False):
        return (load_model(_resolve_path(unet_name), weight_dtype,
                           lazy_cache_mb, lazy_prefetch),)


class TorchGGUFInfo:
    """Report GGUF header info without dequantizing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (_gguf_filenames(),)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "info"
    CATEGORY = "loaders"

    def info(self, unet_name):
        path = _resolve_path(unet_name)
        metadata, tensors = read_gguf_info(path)
        types = {}
        params = 0
        for t in tensors:
            types[t["type"]] = types.get(t["type"], 0) + 1
            n = 1
            for d in t["shape"]:
                n *= d
            params += n
        lines = [
            f"file: {os.path.basename(path)} "
            f"({os.path.getsize(path) / 2**30:.2f} GiB)",
            f"architecture: {metadata.get('general.architecture')}",
            f"name: {metadata.get('general.name')}",
            f"tensors: {len(tensors)}, parameters: {params / 1e9:.2f}B",
            "types: " + ", ".join(f"{k} x{v}" for k, v in
                                  sorted(types.items())),
            f"dequantized size: bf16 {params * 2 / 2**30:.2f} GiB, "
            f"fp8 {params / 2**30:.2f} GiB, "
            f"fp32 {params * 4 / 2**30:.2f} GiB",
        ]
        text = "\n".join(lines)
        log.info("torch-gguf info:\n%s", text)
        return (text,)


NODE_CLASS_MAPPINGS = {
    "TorchGGUFUNETLoader": TorchGGUFUNETLoader,
    "TorchGGUFInfo": TorchGGUFInfo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TorchGGUFUNETLoader": "Load Diffusion Model (torch-gguf)",
    "TorchGGUFInfo": "GGUF Info (torch-gguf)",
}
