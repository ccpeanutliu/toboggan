"""E2M1 pair decoding and an offline weight-only calibration experiment.

DeepSeek-V4.1-Flash-1214 8108c1f inference/model.py:Linear and
inference/kernel.py:fp4_gemm describe packed K and one UE8M0 per 32
values. Transformers 5.27.0 integrations/mxfp4.py:_convert_moe_packed_tensors
is the independent low-nibble-first decoding reference. The experiment
adapts the scale rule from fp4_quant_kernel to dense weights. No claim of
recreating the training quantizer or its FP8-activation matmul.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from engine.loader.fp8 import _cast, _read_pair

_GROUP = 32


@dataclass(frozen=True)
class FP4Weight:
    """Unsigned bytes, two E2M1 values along K. Scale is a positive power of two."""

    data: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self):
        if (
            self.data.dtype != torch.uint8
            or self.data.ndim != 2
            or not self.data.numel()
            or self.data.shape[1] % (_GROUP // 2)
        ):
            raise ValueError("expected a nonempty byte matrix with 16 bytes per group")
        m, k2 = self.data.shape
        if (
            self.scale.dtype != torch.float8_e8m0fnu
            or self.scale.device != self.data.device
            or self.scale.shape != (m, k2 // (_GROUP // 2))
            or not torch.isfinite(self.scale.float()).all()
        ):
            raise ValueError("invalid UE8M0 scale grid or values")

    @property
    def nbytes(self) -> int:
        return self.data.nbytes + self.scale.nbytes

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        packed = self.data
        table = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32
        )
        table = torch.cat((table, -table))
        pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
        grouped = table[pairs.int()].reshape(*self.scale.shape, _GROUP)
        return _cast((grouped * self.scale.float().unsqueeze(-1)).flatten(1), dtype)


def load_fp4(
    root: Path, weight: str, scale: str, *, storage: torch.dtype = torch.float4_e2m1fn_x2
) -> FP4Weight:
    """F4 logical columns are unpacked in safetensors headers, packed in PyTorch.

    Explicit I8/U8 storage may be selected for an already byte-packed file.
    Never infer a quantization format from a byte matrix alone.
    """
    names = {torch.float4_e2m1fn_x2: "F4", torch.int8: "I8", torch.uint8: "U8"}
    if storage not in names:
        raise ValueError("expected F4 or explicitly packed byte storage")
    raw, scales = _read_pair(Path(root), weight, scale, (names[storage], "F8_E8M0"))
    return FP4Weight(raw.view(torch.uint8), scales)


@torch.no_grad()
def quantize_fp4(weight: torch.Tensor) -> FP4Weight:
    """Simulate finite E2M1 weights, rounding halfway cases to the even code."""
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.shape[1] % _GROUP
        or weight.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("expected finite floating matrix with 32 values per group")
    grouped = weight.float().unflatten(1, (-1, _GROUP))
    peak = grouped.abs().amax(dim=-1)
    raw_scale = (peak / 6).clamp_min(torch.finfo(torch.float32).tiny)
    scales = raw_scale.log2().ceil().exp2().to(torch.float8_e8m0fnu)
    magnitudes = grouped.abs() / scales.float().unsqueeze(-1)
    # bucketize chooses the lower code on a boundary. At 0.75, 1.75 and
    # 3.5 the higher code is even, so shift those boundaries by one ULP.
    edges = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=weight.device
    )
    odd = edges[1::2]
    odd.copy_(torch.nextafter(odd, torch.zeros_like(odd)))
    codes = torch.bucketize(magnitudes.contiguous(), edges, out_int32=True).to(torch.uint8)
    codes |= torch.signbit(grouped).to(torch.uint8) << 3
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return FP4Weight(packed.flatten(1), scales)


def fp4_linear(
    x: torch.Tensor, weight: FP4Weight, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Explicitly decode to x.dtype and run the original dense projection."""
    return F.linear(x, weight.dequantize(x.dtype), bias)
