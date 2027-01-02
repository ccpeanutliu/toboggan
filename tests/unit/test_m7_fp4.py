import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.integrations.mxfp4 import _convert_moe_packed_tensors

from engine.loader.fp4 import FP4Weight, fp4_linear, load_fp4, quantize_fp4

E8 = torch.float8_e8m0fnu
F4 = torch.float4_e2m1fn_x2


def test_every_byte_pattern_matches_hf_both_signs_and_mixed_scales():
    data = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
    exponents = torch.arange(119, 135, dtype=torch.uint8).reshape(8, 2)
    q = FP4Weight(data, exponents.view(E8))
    ref = _convert_moe_packed_tensors(
        data.reshape(1, 8, 2, 16), exponents[None], dtype=torch.float32
    )[0].T
    assert torch.equal(q.dequantize(), ref)
    assert torch.equal(q.dequantize().signbit(), ref.signbit())
    assert q.nbytes == 272
    x = torch.arange(64, dtype=torch.float32)
    assert torch.equal(fp4_linear(x, q), F.linear(x, ref.contiguous()))


@pytest.mark.parametrize("storage", [F4, torch.int8, torch.uint8])
def test_safetensors_explicit_encoding_and_cross_shard(tmp_path, storage):
    packed = torch.full((2, 16), 0xF2, dtype=torch.uint8)
    scale = torch.tensor([[0.5], [2]], dtype=E8)
    save_file({"w": packed.view(storage)}, tmp_path / "weights.safetensors")
    save_file({"s": scale}, tmp_path / "scales.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "weights.safetensors", "s": "scales.safetensors"}})
    )
    if storage != F4:
        with pytest.raises(ValueError, match="header"):
            load_fp4(tmp_path, "w", "s")
    q = load_fp4(tmp_path, "w", "s", storage=storage)
    assert torch.equal(q.data, packed)
    assert torch.equal(q.dequantize(), torch.tensor([[0.5, -3.0], [2.0, -12.0]]).repeat(1, 16))


def test_round_to_nearest_even_and_group_isolation():
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    w = torch.cat((ties, -ties)).repeat(2)
    q = quantize_fp4(torch.cat((w, w * 4))[None])
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    expected = torch.cat((expected, -expected)).repeat(2)
    assert torch.equal(q.scale.float(), torch.tensor([[1.0, 4.0]]))
    assert torch.equal(q.dequantize(), torch.cat((expected, expected * 4))[None])
    assert q.data[0, 0] == 0x20
    assert q.data[0, 4] == 0xA8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_zero_noncontiguous_and_bias(dtype):
    w = torch.zeros((32, 2), dtype=dtype).T
    w[1, 0] = 4
    q = quantize_fp4(w)
    assert torch.equal(q.dequantize(dtype), w)
    x = torch.ones((4, 32), dtype=dtype)
    bias = torch.tensor([1, 2], dtype=dtype)
    assert torch.equal(fp4_linear(x, q, bias), F.linear(x, w, bias))


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(2, 31),
        torch.ones(1, 16, dtype=torch.uint8),
        torch.ones(2, 33),
        torch.empty(0, 32),
        torch.full((1, 32), float("nan")),
    ],
)
def test_invalid_calibration(bad):
    with pytest.raises(ValueError):
        quantize_fp4(bad)


def test_malformed_bytes_scales_or_decode_overflow():
    data = torch.full((2, 16), 0x77, dtype=torch.uint8)
    scale = torch.ones(2, 1).to(E8)
    for invalid in [scale.float(), scale[:1], torch.full((2, 1), 255, dtype=torch.uint8).view(E8)]:
        with pytest.raises(ValueError, match="scale"):
            FP4Weight(data, invalid)
    for invalid in [data[:, :-1], data.float(), data[:0]]:
        with pytest.raises(ValueError, match="bytes"):
            FP4Weight(invalid, scale)
    with pytest.raises(ValueError, match="nonfinite"):
        FP4Weight(data, torch.full((2, 1), 254, dtype=torch.uint8).view(E8)).dequantize()
