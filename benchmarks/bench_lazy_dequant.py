"""Lazy dequantization benchmark: simulated transformer stack.

24 layers of 4096x4096 Q4_K (default; --layers/--size to shrink
for slow/shared CPUs), repeated steps of Linear forwards with a
small token batch, comparing:
  - lazy, no cache (dequantize every layer every step)
  - lazy, LRU cache with a byte budget (default: half the stack)
  - lazy, cache large enough for the whole stack (= full bf16
    retention, the old per-layer cache behaviour)
  - full bf16 weights (no dequantization)
  - lazy + prefetch lookahead 2 (background thread)

CPU numbers only; GPU numbers need a real card (dequantization
stays on CPU, then copies -- measure on the target machine).
Weights are real quantized tensors (randn * 0.02), not random
bytes: random scale bytes make denormals and measure those.
"""
import argparse
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf.gguf_io import NAME_TYPES, tensor_to_bytes  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "torch_gguf_nodes",
    os.path.join(os.path.dirname(__file__), "..", "comfyui",
                 "ComfyUI-torch-gguf", "nodes.py"))
nodes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nodes)


class CastLinear(torch.nn.Linear):
    def forward(self, input):
        weight, bias = self.cast_bias_weight(input)
        return F.linear(input, weight, bias)

    def cast_bias_weight(self, input=None, dtype=None, device=None,
                         bias_dtype=None, **kw):
        return self.weight, self.bias


class manual_cast:
    Linear = CastLinear
    Conv2d = torch.nn.Conv2d
    Embedding = torch.nn.Embedding
    LayerNorm = torch.nn.LayerNorm
    GroupNorm = torch.nn.GroupNorm


def build_stack(layers, size, cache, prefetch=0):
    LazyOps = nodes.make_lazy_ops(
        types.SimpleNamespace(manual_cast=manual_cast),
        cache=cache, prefetch_lookahead=prefetch)
    stack = []
    for i in range(layers):
        torch.manual_seed(i)
        w = torch.randn(size, size) * 0.02
        raw = tensor_to_bytes(w, NAME_TYPES["Q4_K"])
        qt = nodes.QuantizedTensor(
            torch.frombuffer(bytearray(raw), dtype=torch.uint8),
            [size, size], NAME_TYPES["Q4_K"])
        layer = LazyOps.Linear(size, size, bias=False)
        layer.load_state_dict({"weight": qt})
        stack.append(layer)
    return stack


def run_steps(stack, x, steps):
    for _ in range(steps):
        h = x
        for layer in stack:
            h = torch.tanh(layer(h))
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()
    layers, size, steps = args.layers, args.size, args.steps
    layer_bf16 = size * size * 2
    stack_bf16 = layers * layer_bf16
    x = torch.randn(args.tokens, size, dtype=torch.bfloat16)
    print(f"{layers} layers {size}x{size} Q4_K, {steps} steps, "
          f"tokens={args.tokens}, threads={torch.get_num_threads()}")
    print(f"stack bf16 {stack_bf16 / 2**20:.0f} MiB, "
          f"quantized ~{stack_bf16 * 4.5 / 16 / 2**20:.0f} MiB")

    # per-type dequant timing at this layer size
    torch.manual_seed(0)
    w = torch.randn(size, size) * 0.02
    for name in ("Q4_K", "Q6_K", "Q5_K", "Q8_0", "IQ4_XS"):
        raw = tensor_to_bytes(w, NAME_TYPES[name])
        entry = {"data": torch.frombuffer(bytearray(raw),
                                          dtype=torch.uint8),
                 "type": NAME_TYPES[name], "shape": [size, size]}
        from torch_gguf import dequantize_raw
        dequantize_raw(entry, dtype=torch.bfloat16)
        s = time.perf_counter()
        for _ in range(5):
            dequantize_raw(entry, dtype=torch.bfloat16)
        ms = (time.perf_counter() - s) / 5 * 1000
        print(f"dequant {name}: {ms:.2f} ms/layer "
              f"({size * size / ms / 1e3:.0f} Melem/s)")

    configs = [
        ("lazy no cache", nodes.DequantCache(0), 0),
        ("lazy LRU half stack",
         nodes.DequantCache(stack_bf16 // 2), 0),
        ("lazy LRU full stack", nodes.DequantCache(stack_bf16), 0),
        ("lazy prefetch2 LRU half", nodes.DequantCache(stack_bf16 // 2), 2),
    ]
    for label, cache, prefetch in configs:
        stack = build_stack(layers, size, cache, prefetch)
        run_steps(stack, x, 1)  # warm / fill cache
        cache.hits = cache.misses = cache.evictions = 0
        s = time.perf_counter()
        run_steps(stack, x, steps)
        ms = (time.perf_counter() - s) / steps * 1000
        print(f"{label}: {ms:.1f} ms/step, cache "
              f"{cache.bytes_used / 2**20:.0f} MiB, hits {cache.hits} "
              f"misses {cache.misses} evictions {cache.evictions}")

    # full bf16 reference
    stack = []
    for i in range(layers):
        torch.manual_seed(i)
        lin = torch.nn.Linear(size, size, bias=False,
                              dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.copy_((torch.randn(size, size) * 0.02)
                             .to(torch.bfloat16))
        stack.append(lin)
    run_steps(stack, x, 1)
    s = time.perf_counter()
    run_steps(stack, x, steps)
    print(f"full bf16: {(time.perf_counter() - s) / steps * 1000:.1f} "
          f"ms/step, weights {stack_bf16 / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
