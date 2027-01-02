from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers.integrations.finegrained_fp8 import Fp8Quantize, _dequantize_fp8_weight

from engine.kernels.reference.quant_linear import fp8_linear, quantize_fp8


@pytest.mark.parametrize("ue8m0", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weight_bytes_and_projection_agree_with_hf(dtype, ue8m0):
    gen = torch.Generator().manual_seed(17)
    source = torch.randn(64, 96, generator=gen).to(dtype)
    source[:32, :32] = 0
    source[32:, 32:64] *= 16
    q = quantize_fp8(source, (32, 32), ue8m0=ue8m0)
    cfg = SimpleNamespace(weight_block_size=(32, 32), scale_fmt="ue8m0" if ue8m0 else "float32")
    oracle = Fp8Quantize(SimpleNamespace(quantization_config=cfg))
    ref = oracle._quantize_one("x.weight", source)
    data = ref["x.weight"]
    scale = ref["x.weight_scale_inv"]
    assert torch.equal(q.data.view(torch.uint8), data.view(torch.uint8))
    assert torch.equal(q.scale.float(), scale.float())
    assert q.scale.float()[0, 0] == 1
    x = torch.randn(2, 4, 96, generator=gen).to(dtype)
    bias = torch.randn(64, generator=gen).to(dtype)
    decoded = _dequantize_fp8_weight(data, scale, [32, 32], torch.float32)
    assert torch.equal(fp8_linear(x, q, bias), F.linear(x, decoded.to(dtype), bias))
    # Record that the original dense projection is a distinct quality baseline.
    assert not torch.equal(fp8_linear(x, q), F.linear(x, source))


@pytest.mark.parametrize("size", [(2, 3), (128, 128), (5, 1), (2**30, 2**30)])
def test_tail_is_not_stored(size):
    weight = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    q = quantize_fp8(weight, size)
    assert q.data.shape == weight.shape
    assert q.nbytes == weight.numel() + q.scale.numel() * 4
    for i in range(4):
        for j in range(5):
            br, bc = size
            m, n = i // br, j // bc
            peak = weight[m * br : (m + 1) * br, n * bc : (n + 1) * bc].abs().max()
            assert q.scale[m, n] == pytest.approx(float(peak) / 448 if peak else 1.0)
    assert fp8_linear(torch.ones(5), q).shape == (4,)


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(1),
        torch.empty(1, 0),
        torch.tensor([[float("inf")]]),
        torch.ones(2, 2, dtype=torch.int32),
        torch.tensor([[1e-42]]),
    ],
)
def test_invalid_calibration(bad):
    with pytest.raises(ValueError):
        quantize_fp8(bad)
