"""FP16-expanded vs int8 BitLinear forward, 4096x4096.

CPU numbers unless run on a CUDA machine; on CPU fp16 has no
native matmul on most x86 parts, so read the memory column as
the portable result and the timing as this-machine-only.

    python benchmarks/bench_bitnet_int8.py
"""
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf import BitLinear, BitLinearInt8, ternarize

SIZE = 4096
BATCHES = (1, 32, 512)


def bench(fn, warmup=2, reps=10):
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
    q, scale = ternarize(layer.weight.detach())
    weight_fp16 = (q * scale).half()  # expanded once, kept resident

    sizes = int8_layer.storage_bytes()
    print(f"device={device} weight {SIZE}x{SIZE} storage: "
          f"fp16={sizes['fp16']} B, int8={sizes['int8']} B, "
          f"packed={sizes['packed']} B")
    print(f"{'batch':>6} {'fp16 ms':>10} {'int8 ms':>10} "
          f"{'fp16/int8':>10} {'rel err':>10}")
    for batch in BATCHES:
        x = torch.randn(batch, SIZE, device=device)
        x16 = x.half()

        def fp16_fwd():
            return F.linear(x16, weight_fp16)

        def int8_fwd():
            return int8_layer(x)

        if device == "cuda":
            torch.cuda.synchronize()
        reps = 20 if batch < 512 else 5
        t_fp16 = bench(fp16_fwd, reps=reps)
        t_int8 = bench(int8_fwd, reps=reps)
        with torch.no_grad():
            ref = layer(x)
        rel = ((int8_fwd() - ref).norm() / ref.norm()).item()
        print(f"{batch:>6} {t_fp16:>10.2f} {t_int8:>10.2f} "
              f"{t_fp16 / t_int8:>10.2f} {rel:>10.2e}")


if __name__ == "__main__":
    main()
