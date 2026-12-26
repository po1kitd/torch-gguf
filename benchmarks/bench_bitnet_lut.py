"""FP16-expanded vs int8 vs LUT BitLinear forward, 4096x4096.

The LUT path is the pure-torch reference (81-entry table per
4-activation group, gather + sum); native T-MAC / bitnet.cpp TL
kernels get their speed from SIMD table lookups with int8
activations, which torch gather does not reproduce, so expect
LUT to lose here. The portable result is storage: packed LUT
weight is 0.25 byte/weight (plus 0.25 for the precomputed
base-3 index). CPU numbers unless run on a CUDA machine; on CPU
fp16 has no native matmul on most x86 parts.

    python benchmarks/bench_bitnet_lut.py
"""
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf import BitLinear, BitLinearInt8, BitLinearLUT, ternarize

SIZE = 4096
BATCHES = (1, 32, 512)
REPS = {1: 20, 32: 5, 512: 3}


def bench(fn, warmup=1, reps=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000.0  # ms


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = BitLinear(SIZE, SIZE, quantize_activations=True).to(device)
    int8_layer = BitLinearInt8.from_bitlinear(layer).to(device)
    lut_layer = BitLinearLUT.from_bitlinear(
        layer, quantize_activations=True).to(device)
    q, scale = ternarize(layer.weight.detach())
    weight_fp16 = (q * scale).half()  # expanded once, kept resident

    sizes = lut_layer.storage_bytes()
    print(f"device={device} weight {SIZE}x{SIZE} storage: "
          f"fp16={sizes['fp16']} B, int8={sizes['int8']} B, "
          f"lut_packed={sizes['lut_packed']} B, "
          f"lut_total={sizes['lut_total']} B, "
          f"packed5={sizes['packed']} B")
    print(f"{'batch':>6} {'fp16 ms':>10} {'int8 ms':>10} "
          f"{'lut ms':>10} {'lut rel err':>12}")
    for batch in BATCHES:
        x = torch.randn(batch, SIZE, device=device)
        x16 = x.half()

        def fp16_fwd():
            return F.linear(x16, weight_fp16)

        def int8_fwd():
            return int8_layer(x)

        def lut_fwd():
            return lut_layer(x)

        reps = REPS[batch]
        t_fp16 = bench(fp16_fwd, reps=reps)
        t_int8 = bench(int8_fwd, reps=reps)
        t_lut = bench(lut_fwd, reps=reps)
        with torch.no_grad():
            ref = layer(x)
        rel = ((lut_fwd() - ref).norm() / ref.norm()).item()
        print(f"{batch:>6} {t_fp16:>10.2f} {t_int8:>10.2f} "
              f"{t_lut:>10.2f} {rel:>12.2e}")


if __name__ == "__main__":
    main()
