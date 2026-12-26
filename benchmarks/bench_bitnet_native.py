"""Fused native LUT kernel vs pure-torch LUT vs int8, 4096x4096.

The native kernel (native/lut_bitnet.c) does the same 81-entry
table lookup as BitLinearLUT but fused in C: accumulators stay
in registers, no M*N*(K/4) gather intermediate is materialized.
Activations are int8-quantized per token in both LUT paths and
in BitLinearInt8, so all three compute the same thing.

    python benchmarks/bench_bitnet_native.py

CPU numbers.  Native is shown single-threaded and with OpenMP
(default thread count, printed); on a CPU-quota-limited VM the
OpenMP default can oversubscribe and lose to fewer threads.
The packed->idx preparation is a one-time per-weight cost
(printed), amortized like a model load.
"""
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf import BitLinear, BitLinearInt8, BitLinearLUT
from torch_gguf.lut_native import lut_matmul, prepare_idx

SIZE = 4096
BATCHES = (1, 32, 512)
REPS = {1: 20, 32: 5, 512: 3}
REPS_TORCH_LUT = {1: 5, 32: 2, 512: 1}  # it is ~500x slower


def bench(fn, reps):
    fn()  # warmup (also builds/caches the native idx layout)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000.0  # ms


def main():
    torch.manual_seed(0)
    layer = BitLinear(SIZE, SIZE, quantize_activations=True)
    int8_layer = BitLinearInt8.from_bitlinear(layer)
    lut_layer = BitLinearLUT.from_bitlinear(
        layer, quantize_activations=True)
    packed = lut_layer.weight_packed
    scale = float(lut_layer.weight_scale)

    t0 = time.perf_counter()
    prepare_idx(packed)
    prepare_ms = (time.perf_counter() - t0) * 1000.0

    sizes = lut_layer.storage_bytes()
    print(f"device=cpu weight {SIZE}x{SIZE} storage: "
          f"int8={sizes['int8']} B, lut_packed={sizes['lut_packed']} B, "
          f"lut_idx={sizes['lut_idx']} B, fp16={sizes['fp16']} B")
    print(f"prepare_idx one-time: {prepare_ms:.2f} ms; "
          f"torch threads={torch.get_num_threads()}, "
          f"cpu_count={os.cpu_count()}")
    print(f"{'batch':>6} {'native1 ms':>11} {'nativeOMP ms':>13} "
          f"{'torchLUT ms':>12} {'int8 ms':>10} {'native rel err':>15}")
    for batch in BATCHES:
        x = torch.randn(batch, SIZE)
        t_native1 = bench(lambda: lut_matmul(x, packed, scale,
                                             nthreads=1),
                          REPS[batch])
        t_native_omp = bench(lambda: lut_matmul(x, packed, scale,
                                                nthreads=0),
                             REPS[batch])
        t_torch_lut = bench(lambda: lut_layer(x),
                            REPS_TORCH_LUT[batch])
        t_int8 = bench(lambda: int8_layer(x), REPS[batch])
        ref = lut_layer(x)
        got = lut_matmul(x, packed, scale, nthreads=1)
        rel = ((got - ref).norm() / ref.norm()).item()
        print(f"{batch:>6} {t_native1:>11.2f} {t_native_omp:>13.2f} "
              f"{t_torch_lut:>12.2f} {t_int8:>10.2f} {rel:>15.2e}")


if __name__ == "__main__":
    main()
