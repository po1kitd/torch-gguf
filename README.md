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
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 (32 values per block), and the
k-quants Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K (256-value
super-blocks, ggml layout). Quantization and dequantization are
fully vectorized with torch tensor ops.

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
registers (named `__m512i` variables -- an accumulator array
makes GCC spill them to the stack every iteration, measured
40% slower), tokens blocked by 4 so each streamed index byte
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
0.25 byte/weight index beats streaming int8 weights.  At
large batch it still loses badly to int8: `vpgatherdd`
throughput cannot compete with VNNI `vpdpbusd` doing 64 int8
MACs per instruction.  The LUT kernel's value on this CPU is
capacity and small-batch latency, not throughput -- the same
conclusion as the torch reference, just less extreme.

## Tests

```
python tests/test_torch_gguf.py
```

## License

MIT
