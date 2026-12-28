# torch-gguf

GGUF container I/O and BitNet ternary layers for PyTorch.

## GGUF

Read and write GGUF v3 files (the ggml/llama.cpp single-file model
format) directly from PyTorch tensors, with typed metadata and
block quantization.

```python
import torch
from torch_gguf import save_gguf, load_gguf

tensors = {"blk.0.attn_q.weight": torch.randn(64, 32)}
save_gguf("model.gguf", tensors,
          metadata={"general.name": "demo", "llama.block_count": 1},
          quantize={"blk.0.attn_q.weight": "Q8_0"})

loaded, metadata = load_gguf("model.gguf")
```

Supported tensor types: F32, F16, BF16, the legacy block quants
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 (32 values per block), the
k-quants Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K (256-value
super-blocks, ggml layout), IQ4_NL, IQ4_XS, the ternary TQ1_0
and TQ2_0, and MXFP4. The grid IQ types IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S dequantize (codebooks in
`torch_gguf/iq_grids.py`, from ggml) but do not quantize: ggml
quantizes those with an importance matrix, so `save_gguf` with
one of them raises `NotImplementedError` instead of writing a
poor approximation. Quantization and dequantization are fully
vectorized with torch tensor ops.

## BitNet

Ternary {-1, 0, +1} weights (BitNet b1.58 style): absmean
ternarization, straight-through estimator for training, optional
per-token int8 activation quantization, and packed storage
(5 ternary values per byte, 1.6 bits/weight).

```python
from torch_gguf import BitLinear

layer = BitLinear(512, 512)   # nn.Linear drop-in
y = layer(x)                  # effective weights are ternary
packed, scale, shape = layer.ternary_state()
```

For inference, `BitLinearInt8.from_bitlinear(layer)` keeps the
ternary weight as an int8 buffer instead of expanding it to
float on every forward: activations are quantized per token to
int8, the matmul accumulates in int32 (`torch._int_mm` when the
shape allows, int32 fallback otherwise), and the result is
rescaled by act_scale * weight_scale.

Weight storage per weight:

| format | bytes/weight |
|---|---|
| fp16-expanded | 2 |
| int8 (`BitLinearInt8`) | 1 |
| LUT packed 2-bit (`BitLinearLUT`) | 0.25 (+0.25 index) |
| packed ternary (5/byte) | ~0.2 |

`BitLinearLUT.from_bitlinear(layer)` is a lookup-table matmul
in the style of T-MAC and bitnet.cpp's TL kernels: the weight
is packed 2 bits/element (4 per byte, the I2_S/TQ2_0 layout),
activations are grouped by 4 along K, and for each token and
group a table of all 3^4 = 81 partial sums is precomputed;
each output gathers one entry per group (indexed by the
base-3 number of the group's codes) and sums over groups, so
weights never multiply anything. This is a pure-torch
reference: production LUT kernels use int8 activations and
SIMD table lookups, and torch gather does not reproduce that
speed -- expect it to lose to the int8 matmul here. Its value
is the method and the 0.25 byte/weight packed storage.

`benchmarks/bench_bitnet_int8.py` compares the fp16-expanded
and int8 forwards at 4096x4096;
`benchmarks/bench_bitnet_lut.py` adds the LUT forward.

### Native LUT kernel

`native/lut_bitnet.c` is the same LUT method fused in C: table
lookup and int32 accumulation in one loop, accumulators in
registers (named `__m512i` variables; see "What we learned"
below), tokens blocked by 4 so each streamed index byte
feeds 4 lookups, columns blocked by 32.  With AVX-512F the
inner loop is `vpgatherdd` into the 81-entry table; otherwise
a scalar fused loop.  OpenMP parallelizes over token blocks
(over column blocks for batch <= 8, so batch=1 still uses
every thread).  The packed weight is converted once into a
transposed base-3 index layout (`prepare_idx`, 0.25
byte/weight, ~4 ms at 4096x4096), amortized like a model load.

```python
from torch_gguf import BitLinearLUT, lut_matmul

lut = BitLinearLUT.from_bitlinear(layer, quantize_activations=True)
y = lut_matmul(x, lut.weight_packed, float(lut.weight_scale))
```

The ctypes wrapper compiles the kernel on first use
(`cc -O3 -march=native -fopenmp -shared -fPIC
-DLUT_BITNET_NO_MAIN`); standalone benchmark:
`cc -O3 -march=native -fopenmp -o lut_bitnet native/lut_bitnet.c -lm`.

Measured on a shared VM (AMD EPYC 9D25, AVX-512 + VNNI,
4 vCPU but ~1.5 CPU quota, so OpenMP numbers vary and can
oversubscribe), 4096x4096, median ms
(`benchmarks/bench_bitnet_native.py`):

| batch | native 1thr | native OpenMP | torch LUT | int8 |
|---|---|---|---|---|
| 1 | 2.09 | 0.66 | 10.35 | 2.56 |
| 32 | 49.05 | 13.77 | 400.84 | 1.42 |
| 512 | 832.25 | 635.16 | 7720.26 | 12.50 |

Fusion buys ~5-9x over the torch LUT single-threaded (more
with OpenMP) and wins at batch=1, where streaming the
0.25 byte/weight index beats streaming int8 weights.

## What we learned (CPU dry run)

Three ways to execute the same ternary layer were compared at
4096x4096 on an AMD EPYC CPU (AVX-512 + VNNI; medians, shared
VM, so absolute times vary between runs): FP16-expanded
(`BitLinear`), int8 (`BitLinearInt8`, `torch._int_mm`), and
LUT table lookup (`BitLinearLUT`, 81-entry table per 4-group,
weights packed 2 bits/element), plus the fused native LUT
kernel above.

Weight storage at 4096x4096:

| path | storage |
|---|---|
| FP16-expanded | 33.6 MB (2 B/weight) |
| int8 | 16.8 MB (1 B/weight) |
| LUT packed | 4.2 MB (0.25 B/weight; the prepared base-3 index is another 0.25 B/weight) |

Findings:

- **Pure-torch LUT loses on memory traffic, not table cache
  misses.** It is ~500x slower than int8 at batch 512
  (8326 ms vs 16 ms in one run). The table itself is
  332 KB/token, L2-sized; the cost is that `gather`
  materializes an M*N*(K/4) intermediate tensor -- 537 MB
  written and re-read at batch 32. Torch ops materialize
  their output at every op boundary, so lookup results
  cannot stay in registers and accumulate in place.
- **Fusing the kernel fixes the intermediate, not the
  arithmetic gap.** The native kernel is 5-9x faster than
  torch LUT single-threaded and beats int8 at batch=1
  (0.66 ms OpenMP vs 2.56 ms), because the streamed weight
  index is 1/4 the size of int8 weights. At large batch it
  is still ~50x slower than int8: `vpgatherdd` throughput
  cannot match VNNI `vpdpbusd` at 64 int8 MACs per
  instruction (see the table above).
- **How accumulators are written decides register
  allocation.** An accumulator array (`acc[4][2]`) made GCC
  spill to the stack every iteration (~40% slower); named
  `__m512i` variables stayed in registers. Fusing the loop
  is necessary but not sufficient.
- **The int8 path's portable win is memory.** On this CPU
  it is slower than FP16-expanded at batch=1 (activation
  quantization is a fixed cost), ~10x faster at batch 32
  and ~38x at batch 512 -- but CPU FP16 matmul is not
  native here, so those ratios are inflated. The result
  that transfers is halving weight storage vs FP16, with
  exact agreement up to rounding (relative error ~1e-7).
- **Conclusion:** LUT's value is capacity and small-batch
  latency, not throughput. Where a tensor/VNNI unit exists,
  the practical optimum is to store and transfer weights
  packed (2-bit), expand to int8 on device, and compute
  with int8 matmul. LUT wins only where no such unit exists
  (small CPUs, dedicated ternary hardware).

`load_gguf(path, dtype=torch.bfloat16)` converts each tensor right
after dequantization (peak memory: one float32 tensor plus the
converted dict); `read_gguf_info(path)` returns metadata and tensor
names/shapes/types without dequantizing.

## ComfyUI custom node

`comfyui/ComfyUI-torch-gguf/` is a ComfyUI loader node
(`TorchGGUFUNETLoader`, plus `TorchGGUFInfo`) that dequantizes a
GGUF diffusion model to bf16/fp16/fp32/fp8 and hands it to
`comfy.sd.load_diffusion_model_state_dict` — a drop-in replacement
for city96's `UnetLoaderGGUF`, built to compare full dequantization
against lazy quantized ops. See `comfyui/README.md` for install,
usage, and the memory limits (a 32B model at bf16 is ~64 GiB and
will not fit a 12GB card; that trade-off is the point).

## Tests

```
python tests/test_torch_gguf.py
```

## License

MIT
