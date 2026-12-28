import os
import shutil
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from torch_gguf import gguf_io
from torch_gguf import (BitLinear, dequantize_raw, BitLinearInt8, BitLinearLUT,
                        load_gguf, lut_matmul, pack_ternary,
                        pack_ternary_2bit, save_gguf, ternarize,
                        unpack_ternary, unpack_ternary_2bit)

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


def test_bitlinear_lut():
    rng_state = torch.get_rng_state()
    torch.manual_seed(2)
    # 2-bit pack/unpack roundtrip, 4 values per byte.
    q = torch.randint(-1, 2, (48, 64)).to(torch.int8)
    packed = pack_ternary_2bit(q)
    assert packed.shape == (48, 16) and packed.dtype == torch.uint8
    assert torch.equal(unpack_ternary_2bit(packed), q)
    # Exact vs the float path with float activations.
    for in_f, out_f in [(64, 48), (512, 256)]:
        layer = BitLinear(in_f, out_f, bias=True,
                          quantize_activations=False)
        lut = BitLinearLUT.from_bitlinear(layer)
        assert lut.weight_packed.shape == (out_f, in_f // 4)
        assert lut.idx.min() >= 0 and lut.idx.max() <= 80
        for batch in (1, 7, 32):
            x = torch.randn(batch, in_f)
            with torch.no_grad():
                ref = layer(x)
            got = lut(x)
            rel = ((got - ref).norm() / ref.norm()).item()
            print(f"lut vs float {in_f}x{out_f} batch={batch} "
                  f"rel err {rel:.2e}")
            assert rel < 1e-5, rel
    # from_float agrees with from_bitlinear on the same weight.
    layer = BitLinear(64, 48, bias=True, quantize_activations=False)
    other = BitLinearLUT.from_float(layer.weight.detach(),
                                    bias=layer.bias.detach())
    lut = BitLinearLUT.from_bitlinear(layer)
    assert torch.equal(other.weight_packed, lut.weight_packed)
    assert torch.equal(other.idx, lut.idx)
    # int8-activation path is comparable to BitLinearInt8.
    lut_q = BitLinearLUT.from_bitlinear(layer,
                                        quantize_activations=True)
    int8_layer = BitLinearInt8.from_bitlinear(layer)
    x = torch.randn(16, 64)
    rel = ((lut_q(x) - int8_layer(x)).norm()
           / int8_layer(x).norm()).item()
    print(f"lut(int8 act) vs int8 rel err {rel:.2e}")
    assert rel < 0.02, rel
    # in_features not divisible by 4 is rejected.
    try:
        BitLinearLUT(50, 30)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    # Storage: packed 0.25 B/weight, idx another 0.25 B/weight.
    sizes = lut.storage_bytes()
    n = 64 * 48
    assert sizes["lut_packed"] == n // 4
    assert sizes["lut_idx"] == n // 4
    assert sizes["lut_total"] == n // 2
    assert sizes["int8"] == n and sizes["fp16"] == 2 * n
    torch.set_rng_state(rng_state)


def test_bitlinear_lut_native():
    if shutil.which("cc") is None:
        print("lut native: skipped (no cc)")
        return
    rng_state = torch.get_rng_state()
    torch.manual_seed(3)
    # Same int8 activation quantization as BitLinearLUT with
    # quantize_activations=True, so the fused C kernel must
    # match it to float rounding.  N=30 exercises the scalar
    # tail path (not a multiple of the 32-column block).
    for in_f, out_f in [(64, 48), (512, 256), (64, 30)]:
        layer = BitLinear(in_f, out_f, quantize_activations=True)
        lut = BitLinearLUT.from_bitlinear(
            layer, quantize_activations=True)
        for batch in (1, 7, 32):
            x = torch.randn(batch, in_f)
            ref = lut(x)
            for nthreads in (1, 0):
                got = lut_matmul(x, lut.weight_packed,
                                 float(lut.weight_scale),
                                 nthreads=nthreads)
                rel = ((got - ref).norm() / ref.norm()).item()
                print(f"lut native {in_f}x{out_f} batch={batch} "
                      f"threads={nthreads} rel err {rel:.2e}")
                assert rel < 1e-5, rel
    torch.set_rng_state(rng_state)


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


def test_iq_tq_mxfp4_quantize_roundtrip():
    # quantizable types: nearest-table / ternary / E2M1 fits
    for qtype, tol in [("IQ4_NL", 0.6), ("IQ4_XS", 0.6),
                       ("TQ1_0", 2.5), ("TQ2_0", 2.5),
                       ("MXFP4", 1.0)]:
        w = torch.randn(64, 256)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.gguf")
            save_gguf(path, {"w": w}, quantize={"w": qtype})
            loaded, _ = load_gguf(path)
        err = (loaded["w"] - w).abs().max().item()
        print(qtype, "max err", err)
        assert err < tol, (qtype, err)


def test_iq_grid_dequantize_only():
    # grid IQ types dequantize (verified byte-exact against gguf-py
    # during development) but refuse to quantize
    import struct as _struct
    sizes = {"IQ2_XXS": 66, "IQ2_XS": 74, "IQ3_XXS": 98,
             "IQ1_S": 50, "IQ3_S": 110, "IQ2_S": 82, "IQ1_M": 56}
    for qtype, block_bytes in sizes.items():
        data = bytearray(block_bytes * 4)
        if qtype != "IQ1_M":
            data[0:2] = _struct.pack("<e", 0.01)
        y = gguf_io.bytes_to_tensor(bytes(data),
                                    gguf_io.NAME_TYPES[qtype], (1024,))
        assert y.shape == (1024,) and torch.isfinite(y).all(), qtype
        try:
            gguf_io.tensor_to_bytes(torch.randn(256),
                                    gguf_io.NAME_TYPES[qtype])
        except NotImplementedError:
            pass
        else:
            raise AssertionError(f"{qtype} should refuse to quantize")


def test_load_gguf_dtype_and_info():
    import os, tempfile
    tensors = {"w": torch.randn(64, 32), "b": torch.randn(32)}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.gguf")
        save_gguf(path, tensors,
                  metadata={"general.architecture": "flux"},
                  quantize={"w": "Q4_K"})
        sd, meta = load_gguf(path)  # default stays float32
        assert sd["w"].dtype == torch.float32
        sd, meta = load_gguf(path, dtype=torch.bfloat16)
        assert sd["w"].dtype == torch.bfloat16
        assert sd["b"].dtype == torch.bfloat16
        from torch_gguf import read_gguf_info
        meta, infos = read_gguf_info(path)
        assert meta["general.architecture"] == "flux"
        by_name = {t["name"]: t for t in infos}
        assert by_name["w"]["type"] == "Q4_K"
        assert by_name["w"]["shape"] == [64, 32]


def test_comfyui_nodes_mocked():
    # Mock folder_paths + comfy.sd, load a tiny GGUF through the node.
    import importlib.util, os, sys, tempfile, types
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location(
        "torch_gguf_nodes",
        os.path.join(root, "comfyui", "ComfyUI-torch-gguf", "nodes.py"))
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.gguf")
        save_gguf(path,
                  {"model.diffusion_model.double_blocks.0.weight":
                   torch.randn(64, 32),
                   "model.diffusion_model.norm.weight": torch.randn(32)},
                  metadata={"general.architecture": "flux"},
                  quantize={"model.diffusion_model.double_blocks.0.weight":
                            "Q4_K"})
        nodes.folder_paths = types.SimpleNamespace(
            get_filename_list=lambda key: ["tiny.gguf"]
            if key == "unet_gguf" else [],
            get_full_path=lambda key, name: path
            if key == "unet_gguf" else None)
        seen = {}
        comfy = types.ModuleType("comfy")
        comfy.sd = types.SimpleNamespace(
            load_diffusion_model_state_dict=lambda sd, model_options={}:
            seen.update(sd=sd, model_options=model_options) or "MODEL")
        sys.modules["comfy"] = comfy
        sys.modules["comfy.sd"] = comfy.sd
        try:
            loader = nodes.TorchGGUFUNETLoader()
            assert loader.INPUT_TYPES()["required"]["unet_name"][0] == \
                ["tiny.gguf"]
            (model,) = loader.load_unet("tiny.gguf", "fp8_e4m3fn_fast")
            assert model == "MODEL"
            sd = seen["sd"]
            # prefix stripped, 2D fp8, 1D kept bf16
            assert set(sd) == {"double_blocks.0.weight", "norm.weight"}
            assert sd["double_blocks.0.weight"].dtype == \
                torch.float8_e4m3fn
            assert sd["norm.weight"].dtype == torch.bfloat16
            assert seen["model_options"] == {"fp8_optimizations": True}
            (text,) = nodes.TorchGGUFInfo().info("tiny.gguf")
            assert "architecture: flux" in text and "Q4_K x1" in text
        finally:
            del sys.modules["comfy"], sys.modules["comfy.sd"]


def test_lazy_linear_matches_dequantized():
    import importlib.util, os, sys, tempfile, types
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location(
        "torch_gguf_nodes_lazy",
        os.path.join(root, "comfyui", "ComfyUI-torch-gguf", "nodes.py"))
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)

    # Mock comfy.ops.manual_cast with plain torch layers whose
    # forward goes through cast_bias_weight like ComfyUI's.
    class CastLinear(torch.nn.Linear):
        def forward(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.linear(input, weight, bias)

        def cast_bias_weight(self, input=None, dtype=None,
                             device=None, bias_dtype=None, **kw):
            return self.weight, self.bias

    class manual_cast:
        Linear = CastLinear
        Conv2d = torch.nn.Conv2d
        Embedding = torch.nn.Embedding
        LayerNorm = torch.nn.LayerNorm
        GroupNorm = torch.nn.GroupNorm
    LazyOps = nodes.make_lazy_ops(
        types.SimpleNamespace(manual_cast=manual_cast))

    torch.manual_seed(0)
    w = torch.randn(64, 32)
    b = torch.randn(64)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.gguf")
        save_gguf(path, {"weight": w, "bias": b},
                  metadata={"general.architecture": "flux"},
                  quantize={"weight": "Q4_K"})
        from torch_gguf import load_gguf_raw, dequantize_raw
        raw, _ = load_gguf_raw(path)
        entry = raw["weight"]
        qt = nodes.QuantizedTensor(entry["data"], entry["shape"],
                                   entry["type"])
        assert qt.shape == (64, 32) and qt.dtype == torch.uint8

        layer = LazyOps.Linear(32, 64)
        layer.load_state_dict({"weight": qt, "bias": b})
        x = torch.randn(4, 32)
        y_lazy = layer(x)
        ref = torch.nn.functional.linear(
            x, dequantize_raw(entry), b)
        assert torch.allclose(y_lazy, ref, atol=1e-6), \
            (y_lazy - ref).abs().max()
        # cache: second forward reuses, clearing drops it
        assert layer._dequant_cache is not None
        assert torch.allclose(layer(x), ref, atol=1e-6)
        layer.clear_dequant_cache()
        assert layer._dequant_cache is None
        # bf16 compute dtype conversion
        y_bf16 = layer(x.to(torch.bfloat16))
        assert y_bf16.dtype == torch.bfloat16


def test_dequant_cache_budget_and_admission():
    import importlib.util, os
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location(
        "torch_gguf_nodes_cache",
        os.path.join(root, "comfyui", "ComfyUI-torch-gguf", "nodes.py"))
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)
    # budget holds 2 of 4 entries; cyclic scan must still hit
    cache = nodes.DequantCache(2 * 1024)
    entry = lambda: torch.zeros(512, dtype=torch.bfloat16)
    for step in range(4):
        for k in range(4):
            if cache.get(k) is None:
                cache.put(k, entry())
    assert cache.bytes_used <= 2 * 1024
    assert len(cache) == 2
    assert cache.hits > 0, "admission control failed: cyclic 0 hits"
    # oversized entry never cached; budget 0 disables
    cache.put("big", torch.zeros(4096, dtype=torch.bfloat16))
    assert cache.get("big") is None
    off = nodes.DequantCache(0)
    off.put(1, entry())
    assert off.get(1) is None and len(off) == 0
    cache.clear()
    assert len(cache) == 0 and cache.bytes_used == 0


def test_dequant_raw_tensor_path_exact():
    # tensor-native dequantize_raw must match the bytes path exactly
    from torch_gguf.gguf_io import bytes_to_tensor, NAME_TYPES, tensor_to_bytes
    torch.manual_seed(3)
    for name in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS"):
        w = torch.randn(256, 256) * 0.02
        raw = tensor_to_bytes(w, NAME_TYPES[name])
        via_bytes = bytes_to_tensor(raw, NAME_TYPES[name], [256, 256])
        entry = {"data": torch.frombuffer(bytearray(raw),
                                          dtype=torch.uint8),
                 "type": NAME_TYPES[name], "shape": [256, 256]}
        via_tensor = dequantize_raw(entry)
        assert torch.equal(via_bytes, via_tensor), name
        assert torch.equal(
            via_bytes.to(torch.bfloat16),
            dequantize_raw(entry, dtype=torch.bfloat16)), name


def test_dequant_device_preservation_and_size_declaration():
    # GPU lazy path: dequantize_raw(device=...) must keep the
    # result on that device and stay bit-exact vs the default
    # path. No GPU here, so device="cpu" exercises the same code
    # (constants/grids are built on the input device).
    from torch_gguf.gguf_io import NAME_TYPES, TYPE_BLOCK, tensor_to_bytes
    torch.manual_seed(7)
    for name in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q2_K", "Q3_K",
                 "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0", "MXFP4"):
        w = torch.randn(256, 256) * 0.02
        raw = tensor_to_bytes(w, NAME_TYPES[name])
        entry = {"data": torch.frombuffer(bytearray(raw),
                                          dtype=torch.uint8),
                 "type": NAME_TYPES[name], "shape": [256, 256]}
        ref = dequantize_raw(entry)
        on_dev = dequantize_raw(entry, device="cpu")
        assert on_dev.device.type == "cpu"
        assert torch.equal(ref, on_dev), name
    # grid IQ types (dequantize-only): random blocks, d fields
    # may be NaN -- equality of the two paths is what matters,
    # compare with equal_nan via isnan mask + values elsewhere.
    for name in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
                 "IQ3_XXS", "IQ3_S"):
        elems, nbytes = TYPE_BLOCK[NAME_TYPES[name]]
        data = torch.randint(0, 256, (nbytes * 4,), dtype=torch.uint8)
        entry = {"data": data, "type": NAME_TYPES[name],
                 "shape": [elems * 4]}
        ref = dequantize_raw(entry)
        on_dev = dequantize_raw(entry, device="cpu")
        assert torch.equal(torch.isnan(ref), torch.isnan(on_dev)), name
        mask = ~torch.isnan(ref)
        assert torch.equal(ref[mask], on_dev[mask]), name

    # Node defaults + size declaration via mocked comfy.
    import importlib.util, os, sys, tempfile, types
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location(
        "torch_gguf_nodes_gpu",
        os.path.join(root, "comfyui", "ComfyUI-torch-gguf", "nodes.py"))
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)
    assert nodes.DequantCache().budget_bytes == 512 * 2**20
    inputs = nodes.TorchGGUFUNETLoader.INPUT_TYPES()
    assert inputs["optional"]["lazy_cache_mb"][1]["default"] == 512

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.gguf")
        save_gguf(path,
                  {"double_blocks.0.weight": torch.randn(64, 32),
                   "norm.weight": torch.randn(32)},
                  metadata={"general.architecture": "flux"},
                  quantize={"double_blocks.0.weight": "Q4_K"})
        fake_model = types.SimpleNamespace(size=0)
        comfy = types.ModuleType("comfy")
        comfy.sd = types.SimpleNamespace(
            load_diffusion_model_state_dict=lambda sd, model_options={}:
            fake_model)
        class manual_cast:
            Linear = torch.nn.Linear
            Conv2d = torch.nn.Conv2d
            Embedding = torch.nn.Embedding
            LayerNorm = torch.nn.LayerNorm
            GroupNorm = torch.nn.GroupNorm
        comfy.ops = types.SimpleNamespace(manual_cast=manual_cast)
        sys.modules["comfy"] = comfy
        sys.modules["comfy.sd"] = comfy.sd
        sys.modules["comfy.ops"] = comfy.ops
        try:
            model = nodes.load_model(path, "lazy", lazy_cache_mb=1)
        finally:
            del sys.modules["comfy"], sys.modules["comfy.sd"]
            del sys.modules["comfy.ops"]
        # declared = quantized bytes (64*32/256*144=1152)
        # + plain bf16 norm (64) + cache budget (1 MiB)
        assert model.size == 1152 + 64 + 2**20, model.size


if __name__ == "__main__":
    test_gguf_roundtrip_f32()
    test_gguf_quantized()
    test_ternarize()
    test_pack_unpack()
    test_bitlinear_trains()
    test_bitlinear_int8()
    test_bitlinear_lut()
    test_bitlinear_lut_native()
    test_kquants()
    test_all_qtypes()
    test_q4k_dequant_timing()
    test_iq_tq_mxfp4_quantize_roundtrip()
    test_iq_grid_dequantize_only()
    test_load_gguf_dtype_and_info()
    test_comfyui_nodes_mocked()
    test_lazy_linear_matches_dequantized()
    test_dequant_cache_budget_and_admission()
    test_dequant_raw_tensor_path_exact()
    test_dequant_device_preservation_and_size_declaration()
    print("all tests passed")
