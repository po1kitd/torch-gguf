# Update notes

## 2026-12-28 (night) — GPU dequantization for lazy mode

First comparison against city96 ComfyUI-GGUF on real hardware
(RTX 3060 12GB, z-image-turbo Q4_K_M, seed 20268500, 832x1216,
8 steps): city96 35.5/33.0 s, torch-gguf lazy VBAR OOM twice,
bf16 full expansion 322/395 s (bf16 6B does not fit 12GB and
offloads every step; fp8 is the fair full-expansion control).

Root causes: (1) `dequantize_raw` forced `.cpu()`, so lazy
dequantization ran on CPU and shipped bf16 (2 B/param) over
PCIe every layer every step. (2) Lazy weights are plain
attributes, not Parameters, so ComfyUI's size accounting
could not see them -- the memory manager may not offload the
text encoder/VAE and dynamic-VRAM VBAR sizing derives from
`model_size()`.

Fixes: all dequantizers are now device-correct (constant
tensors, IQ grids and sign tables are built on the input
device); `dequantize_raw(entry, device=...)` moves the
quantized bytes (~0.56 B/param for Q4_K_M) to the target
device and dequantizes there; the node declares
`model.size` = quantized bytes + plain tensors + cache
budget; `lazy_cache_mb` default lowered 2048 -> 512 MiB.
CPU-path output is bit-exact vs before (tested, including
explicit `device="cpu"` for every type, grid IQ included).
GPU exactness/speed still need the 3060 re-measurement:
same conditions, city96 / lazy 512 MiB / lazy 2048 MiB /
fp8 full; record the allocation request size if OOM recurs.

## 2026-12-28 (later) — lazy dequantization speed-up

Profiling found the lazy path's dominant cost was not
dequantization: `dequantize_raw` converted the quantized uint8
tensor to `bytes` via `bytes(tensor.untyped_storage())`, which
iterates in Python — ~1 s for a 576 KiB Q4_K tensor (1024x1024),
about 500x the ~2 ms actual dequantization. The dequantizers
now accept uint8 tensors directly (free slicing, no copy), and
Q4_K/Q5_K/Q6_K scale application is fused in-place. Output is
bit-exact vs the old bytes path (tested for Q4_K, Q5_K, Q6_K,
Q8_0, IQ4_XS, float32 and bf16).

The per-layer one-entry cache also retained every layer after
the first step — the whole model dequantized, defeating lazy
mode. It is replaced by a shared byte-budgeted LRU cache
(`lazy_cache_mb`, default 2048 MiB, 0 disables) with
frequency-based admission: plain LRU under a sub-model budget
scores 0 hits on the cyclic per-step layer scan, admission
control pins a budget-sized subset instead. Optional
`lazy_prefetch` dequantizes the next two layers on a
background thread.

Benchmark (`benchmarks/bench_lazy_dequant.py`, shared VM,
noisy): 8 layers 1024x1024 Q4_K, ms/step — lazy no cache
27.6, half-stack cache 19.8, prefetch + half cache 7.9,
full-stack cache 2.4, full bf16 1.6. Per-layer dequantize to
bf16 at 1024x1024: Q4_K ~2-5 ms, Q5_K ~1.2 ms, Q8_0 ~0.5 ms,
IQ4_XS ~14-20 ms (grid gather). GPU numbers need real
hardware; dequantization is still CPU torch ops + copy, so
tuned kernels (city96) should still win per step.

## 2026-12-28 — IQ/TQ/MXFP4 types and ComfyUI custom node

A large revision in two steps, both verified against the
reference implementation before shipping.

### Step 1: remaining GGUF tensor types (commit 7c782f3)

Added the twelve tensor types that were still missing:

- IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
  IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23),
  IQ1_M (29), TQ1_0 (34), TQ2_0 (35), MXFP4 (39)

With these, every ggml tensor type in current use
dequantizes here: F32/F16/BF16, the legacy quants
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, the k-quants
Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K, all IQ types, both TQ
(ternary) types, and MXFP4.

- The IQ codebooks live in `torch_gguf/iq_grids.py`,
  extracted programmatically from ggml's tables (MIT,
  ggml authors) rather than transcribed by hand. IQ1_S
  and IQ1_M share one grid.
- Verification: random blocks for all twelve new types
  dequantize with max abs diff **0.0** against the
  reference `gguf` package. Quantized output also
  round-trips through the reference dequantizer exactly.
- Quantization is supported for IQ4_NL and IQ4_XS
  (nearest codebook entry), TQ1_0/TQ2_0 (ternary), and
  MXFP4 (E8M0 scale + nearest E2M1 value).
- The grid IQ types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S) are **dequantize-only**: ggml
  quantizes them with an importance matrix, so
  `save_gguf` with one of them raises
  `NotImplementedError` instead of writing a poor
  approximation silently.

### Step 2: ComfyUI custom node with lazy dequantization (commit 024a439)

`comfyui/ComfyUI-torch-gguf/` is a ComfyUI custom node
package, a UNETLoader equivalent for GGUF diffusion
models:

- `TorchGGUFUNETLoader` — lists `.gguf` files from the
  `unet_gguf` / `diffusion_models` / `unet` folders and
  returns a MODEL. `weight_dtype` choices mirror core
  UNETLoader (default/bf16/fp16/fp32/fp8_e4m3fn/
  fp8_e4m3fn_fast/fp8_e5m2) plus **`lazy`**.
- `TorchGGUFInfo` — architecture, tensor/parameter
  counts, per-type breakdown, and bf16/fp8/fp32 size
  estimates, from the header only.

New library APIs behind it: `load_gguf(path, dtype=...)`
converts each tensor right after dequantizing instead of
materializing the whole model in float32;
`read_gguf_info(path)` reads the header only;
`load_gguf_raw(path)` + `dequantize_raw(entry, dtype)`
keep tensors as quantized bytes for lazy use.

**Lazy dequantization** (`weight_dtype=lazy`): weights
stay as quantized bytes in a `QuantizedTensor`; a
`comfy.ops.manual_cast` subclass (the same official
`custom_operations` hook other GGUF loaders use)
dequantizes each layer only at forward time, converts to
the compute dtype, and runs the usual linear/conv.
LoRA weight/bias functions are applied, and a one-entry
per-layer cache avoids re-dequantizing within a step.

Memory, honestly: full expansion of a ~6B model
(z-image) is ~12 GiB in bf16 (tight on a 12 GB card),
~6 GiB in fp8. A ~32B model (FLUX.2 dev) is ~64 GiB
bf16 / ~32 GiB fp8 and does not fit a 12 GB card at
all — lazy mode is required there, at quantized size
plus one layer's dequantized weight. The trade-off is
speed: lazy dequantizes on every forward (cache hits
aside) with plain torch ops, so expect it to lose to
both full bf16 expansion (when that fits) and tuned
GGUF kernels. Measuring that gap on real hardware is
the next step.

Diffusion-model GGUF files keep ComfyUI's original
tensor names, so no architecture-specific key remapping
is needed for flux / z-image; only the common
`model.diffusion_model.` prefix strip and
`comfy.gguf.orig_shape.*` reshapes are applied.
Text-encoder GGUF files (llama.cpp naming) are out of
scope for this node.

## 2026-12-26 — all Q types, vectorization, BitNet inference paths

- Added Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q5_K, Q8_K;
  all quantize/dequantize paths rewritten as vectorized
  torch tensor ops (commit 0e405f6). Verified exact
  against the reference on real z-image Q5_K / Q4_K
  files, ~450x faster than the previous loop version.
- `BitLinearInt8`: ternary weights as an int8 buffer,
  per-token int8 activations, int32 accumulation.
- `BitLinearLUT`: 2-bit packed weights, 81-entry
  partial-sum lookup tables (T-MAC style), plus a fused
  native C kernel (`native/lut_bitnet.c`).
- README "What we learned (CPU dry run)": measured
  comparison of the fp16 / int8 / LUT paths and why
  packed storage + on-device int8 expansion is the
  practical optimum where tensor/VNNI units exist.

## 2026-12-25 — first release

GGUF v3 reader/writer with typed metadata, F32/F16/BF16,
Q8_0/Q4_0, then Q4_K/Q6_K k-quants; BitNet ternary
`BitLinear` with absmean ternarization, STE training,
int8 activations, and 5-values-per-byte packing.
