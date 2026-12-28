# ComfyUI-torch-gguf

ComfyUI custom nodes that load GGUF diffusion models by fully
dequantizing them with [torch-gguf](../README.md), instead of
city96's ComfyUI-GGUF lazy quantized ops. Built to compare the two:
load time, VRAM, sampling speed, and image quality on the same file.

## Install

Copy this folder into ComfyUI's `custom_nodes/`:

```
ComfyUI/custom_nodes/ComfyUI-torch-gguf/
    __init__.py
    nodes.py
    torch_gguf/          <- copy of the repo's torch_gguf/ package
        __init__.py
        gguf_io.py
        iq_grids.py
        bitnet.py
        lut_native.py
```

The node imports `torch_gguf` from, in order: the bundled copy next
to `nodes.py`, an installed `torch_gguf` package, or the repo layout
(`../../torch_gguf`). Restart ComfyUI after installing or updating.

GGUF files are listed from the `unet_gguf`, `diffusion_models`, and
`unet` model folders (`.gguf` only), so files already set up for
ComfyUI-GGUF show up unchanged.

## Nodes

- **Load Diffusion Model (torch-gguf)** (`TorchGGUFUNETLoader`):
  drop-in replacement for `UnetLoaderGGUF` / core `UNETLoader`.
  Inputs: `unet_name`, `weight_dtype`
  (`default`/`bf16`/`fp16`/`fp32`/`fp8_e4m3fn`/`fp8_e4m3fn_fast`/
  `fp8_e5m2`/`lazy`; `default` = bf16).
  Output: `MODEL`.
- **GGUF Info (torch-gguf)** (`TorchGGUFInfo`): architecture, tensor
  count, parameter count, quantization types, and dequantized size
  at bf16/fp8/fp32, without loading the model.

To compare against ComfyUI-GGUF, take a working GGUF workflow and
swap only the loader node, keeping seed, sampler, CLIP and VAE
identical.

## Memory: read this before loading a big model

ComfyUI-GGUF keeps weights quantized (~4.5 bits/weight for Q4_K_M)
and dequantizes per layer during sampling. This node dequantizes
everything up front, so the model occupies its full dtype size:

| model | params | bf16 | fp8 |
|---|---|---|---|
| z-image-turbo | ~6B | ~12 GiB | ~6 GiB |
| FLUX.2 dev | ~32B | ~64 GiB | ~32 GiB |

On a 12GB card (RTX 3060): z-image at fp8 fits comfortably, bf16 is
borderline (ComfyUI offloads to RAM, slower). FLUX.2 dev does not
fit fully dequantized at any dtype — use `lazy` for it (below).
RAM must also hold the dequantized model during load (plus one
float32 tensor at a time).

## Lazy mode (`weight_dtype=lazy`)

Weights stay quantized in RAM; each layer dequantizes only itself
in forward (custom `comfy.ops.manual_cast` subclass passed via
`model_options["custom_operations"]`, the same hook ComfyUI-GGUF
uses; implementation here is original). Memory is the quantized
file size plus the largest single layer dequantized (plus a
a byte-budgeted dequantization cache, `lazy_cache_mb`,
clearable via `LazyOps.clear_caches(model)`), so a 32B Q4_K_M model (~18 GiB
quantized) fits system RAM and streams through 12GB VRAM layer by
layer, like ComfyUI-GGUF.

Speed trade-off: dequantization runs every forward/step unless the
cache hits (same dtype/device and no weight-function change).
The quantized bytes are sent to the compute device first and
dequantized there (GPU dequantization, 2026-12-28): ~0.56 B/param
over PCIe for Q4_K_M instead of bf16's 2 B/param, and the
dequantization itself runs as torch tensor ops on the GPU.
Expect it to still be slower per step than both full bf16 (no
dequantization, if it fits) and city96's tuned kernels; measure
it against ComfyUI-GGUF on the same file/seed to see the gap.

First real-hardware comparison (2026-12-28, RTX 3060 12GB,
z-image-turbo Q4_K_M, seed 20268500, 832x1216, 8 steps): city96
35.5/33.0 s; torch-gguf lazy VBAR OOM twice; bf16 full expansion
322/395 s (does not fit 12GB, offloads every step -- compare
against fp8 full expansion instead). Causes found: lazy
dequantization was forced to CPU (`dequantize_raw` did `.cpu()`),
so every layer/step paid CPU dequantization plus a bf16 PCIe
transfer; and lazy weights are plain attributes, not Parameters,
so ComfyUI's parameter-based size accounting could not see them
(memory manager treats the model as tiny, may not offload the
text encoder/VAE, and dynamic-VRAM VBAR sizing uses
`model_size()`). Fixes: GPU dequantization as above, an explicit
size declaration (`model.size` = quantized bytes + plain tensors
+ cache budget), and the cache default lowered to 512 MiB.
Re-measurement protocol: same file/prompt/seed/size/steps, four
conditions -- city96, lazy with `lazy_cache_mb` 512, lazy with
2048, fp8 full expansion; if OOM recurs, record the allocation
request size from the log.

Options (lazy only): `lazy_cache_mb` (default 512, 0 disables) is
the byte budget of a shared LRU dequantization cache with
frequency-based admission — a plain LRU smaller than the model
scores 0 hits on the cyclic per-step layer scan, so admission
only evicts when the newcomer is hotter than the victim, pinning
a budget-sized subset that hits every step. `lazy_prefetch`
(default off) dequantizes the next two registered layers on a
background thread while the current layer computes; with GPU
dequantization it now also issues GPU work from that thread, so
leave it off until measured.

Measured 2026-12-28 (shared VM, ~1.5 CPU quota, numbers noisy;
`benchmarks/bench_lazy_dequant.py --layers 8 --size 1024`):
the dominant cost was not dequantization at all —
`bytes(tensor.untyped_storage())` in the lazy path took ~1 s
for a 576 KiB Q4_K tensor, ~500x the ~2 ms dequantization.
Removing the bytes round-trip (tensor-native block slicing)
brought a 1024x1024 Q4_K layer from ~1012 ms to ~2-5 ms.
Simulated stack, ms/step: lazy no cache 27.6, cache = half the
stack 19.8 (12/24 hits), prefetch + half cache 7.9, cache =
full stack 2.4, full bf16 1.6. GPU numbers still need a real
card.

1D tensors (norms/biases) are kept at bf16 even in fp8 modes.

## Limits

- Diffusion models only. Text-encoder GGUFs use llama.cpp key
  naming and are not remapped; keep using ComfyUI-GGUF CLIP loaders.
- Key names are taken as-is (diffusion GGUFs for ComfyUI keep
  ComfyUI's original names), with two city96-compatible fixups:
  stripping a uniform `model.diffusion_model.` prefix and applying
  `comfy.gguf.orig_shape.*` reshapes.
- No LoRA patching of quantized weights (there are none left after
  dequantization; ordinary LoRA nodes work on the MODEL as usual).
