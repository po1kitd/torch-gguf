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

## Tests

```
python tests/test_torch_gguf.py
```

## License

MIT
