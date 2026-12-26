import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf import (BitLinear, BitLinearInt8, load_gguf,
                        pack_ternary, save_gguf, ternarize,
                        unpack_ternary)

torch.manual_seed(0)


def test_gguf_roundtrip_f32():
    tensors = {"blk.0.attn_q.weight": torch.randn(64, 32),
               "blk.0.attn_norm.weight": torch.randn(32)}
    meta = {"general.name": "test", "llama.block_count": 1,
            "llama.rope.freq_base": 10000.0, "flag": True,
            "names": ["a", "b"]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.gguf")
        save_gguf(path, tensors, meta)
        loaded, lmeta = load_gguf(path)
    for k, v in tensors.items():
        assert torch.equal(loaded[k], v), k
    assert lmeta["general.name"] == "test"
    assert lmeta["llama.block_count"] == 1
    assert lmeta["flag"] is True
    assert lmeta["names"] == ["a", "b"]


def test_gguf_quantized():
    w = torch.randn(128, 64)
    with tempfile.TemporaryDirectory() as d:
        # Q4_0: 15 levels over ~[-3.5, 3.5] -> step ~0.5, err < step/2
        for qtype, tol in [("Q8_0", 0.02), ("Q4_0", 0.35), ("F16", 0.01)]:
            path = os.path.join(d, "m.gguf")
            save_gguf(path, {"w": w}, quantize={"w": qtype})
            loaded, _ = load_gguf(path)
            err = (loaded["w"] - w).abs().max().item()
            assert err < tol, (qtype, err)


def test_ternarize():
    w = torch.randn(1000)
    q, scale = ternarize(w)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert scale > 0


def test_pack_unpack():
    q = torch.randint(-1, 2, (103,)).float()
    packed = pack_ternary(q)
    assert packed.numel() == 21  # ceil(103/5)
    assert torch.equal(unpack_ternary(packed, 103), q)


def test_bitlinear_trains():
    layer = BitLinear(16, 8)
    x = torch.randn(4, 16)
    loss = layer(x).sum()
    loss.backward()
    assert layer.weight.grad is not None
    assert layer.weight.grad.abs().sum() > 0
    packed, scale, shape = layer.ternary_state()
    q = unpack_ternary(packed, shape[0] * shape[1]).reshape(shape)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}




def test_bitlinear_int8():
    torch.manual_seed(1)
    layer = BitLinear(256, 128, bias=True, quantize_activations=True)
    int8_layer = BitLinearInt8.from_bitlinear(layer)
    assert int8_layer.weight_int8.dtype == torch.int8
    assert set(int8_layer.weight_int8.unique().tolist()) <= {-1, 0, 1}
    # Same ternary weight + same per-token int8 activations, so the
    # int8 path must match the float path closely (only rounding of
    # the activation codes differs in order of operations).
    for batch in (1, 32):
        x = torch.randn(batch, 256)
        with torch.no_grad():
            ref = layer(x)
        got = int8_layer(x)
        rel = ((got - ref).norm() / ref.norm()).item()
        print(f"int8 vs float batch={batch} rel err {rel:.2e}")
        assert rel < 0.02, rel
    # from_float agrees with from_bitlinear on the same weight.
    other = BitLinearInt8.from_float(layer.weight.detach(),
                                     bias=layer.bias.detach())
    assert torch.equal(other.weight_int8, int8_layer.weight_int8)
    assert abs(other.weight_scale.item()
               - int8_layer.weight_scale.item()) < 1e-6
    # Odd shapes take the int32 fallback and stay correct.
    odd = BitLinearInt8.from_float(torch.randn(30, 50))
    y = odd(torch.randn(3, 50))
    assert y.shape == (3, 30)
    # Storage: int8 1 B/weight, fp16 2 B, packed 5 values/byte.
    sizes = int8_layer.storage_bytes()
    n = 256 * 128
    assert sizes == {"int8": n, "fp16": 2 * n, "packed": (n + 4) // 5}


def test_kquants():
    w = torch.randn(512, 256)
    with tempfile.TemporaryDirectory() as d:
        for qtype, tol in [("Q4_K", 0.3), ("Q6_K", 0.1)]:
            path = os.path.join(d, "m.gguf")
            save_gguf(path, {"w": w}, quantize={"w": qtype})
            loaded, _ = load_gguf(path)
            err = (loaded["w"] - w).abs().max().item()
            print(qtype, "max err", err)
            assert err < tol, (qtype, err)


def test_all_qtypes():
    w = torch.randn(512, 256)
    tols = [("Q4_1", 0.25), ("Q5_0", 0.17), ("Q5_1", 0.15),
            ("Q8_1", 0.02), ("Q2_K", 1.2), ("Q3_K", 0.85),  # Q2_K: 4 levels, range ~6
            ("Q5_K", 0.15), ("Q8_K", 0.02)]
    with tempfile.TemporaryDirectory() as d:
        for qtype, tol in tols:
            path = os.path.join(d, "m.gguf")
            save_gguf(path, {"w": w}, quantize={"w": qtype})
            loaded, _ = load_gguf(path)
            err = (loaded["w"] - w).abs().max().item()
            print(qtype, "max err", err)
            assert err < tol, (qtype, err)


def test_q4k_dequant_timing():
    w = torch.randn(4096, 4096)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.gguf")
        save_gguf(path, {"w": w}, quantize={"w": "Q4_K"})
        t0 = time.perf_counter()
        loaded, _ = load_gguf(path)
        dt = time.perf_counter() - t0
    err = (loaded["w"] - w).abs().max().item()
    print(f"Q4_K dequant 4096x4096: {dt:.3f}s, max err {err:.4f}")
    assert err < 0.3


if __name__ == "__main__":
    test_gguf_roundtrip_f32()
    test_gguf_quantized()
    test_ternarize()
    test_pack_unpack()
    test_bitlinear_trains()
    test_bitlinear_int8()
    test_kquants()
    test_all_qtypes()
    test_q4k_dequant_timing()
    print("all tests passed")
