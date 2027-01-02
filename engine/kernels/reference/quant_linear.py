"""Weight-only FP8 diagnostics, no registration in the serving path.

The scale convention follows Transformers 5.27.0
integrations/finegrained_fp8.py:Fp8Quantize._quantize_one. Lab-only tail
tiles use zero padding during calibration. The dense matmul deliberately
includes full dequantization. No FP8 activation or native GEMM claim.
"""

import torch
import torch.nn.functional as F

from engine.loader.fp8 import FP8Weight, _tile


@torch.no_grad()
def quantize_fp8(
    weight: torch.Tensor, block_size: tuple[int, int] = (128, 128), *, ue8m0: bool = False
) -> FP8Weight:
    """Per-tile, max-absolute calibration. A zero tile gets unit scale."""
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or not torch.isfinite(weight).all()
        or type(ue8m0) is not bool
    ):
        raise ValueError("expected finite floating matrix and explicit boolean ue8m0")
    br, bc = _tile(block_size)
    m, n = weight.shape
    # Don't allocate whole padding tiles larger than the input.
    br, bc = min(m, br), min(n, bc)
    padded = F.pad(weight.float(), (0, -n % bc, 0, -m % br))
    tiles = padded.reshape(padded.shape[0] // br, br, padded.shape[1] // bc, bc)
    peak = tiles.abs().amax(dim=(1, 3))
    limit = torch.finfo(torch.float8_e4m3fn).max
    factor = torch.where(peak == 0, 1.0, limit / peak)
    scale = factor.reciprocal()
    if ue8m0:
        exponents = scale.clamp_min(torch.finfo(torch.float32).tiny).log2().ceil()
        scale = exponents.exp2().to(torch.float8_e8m0fnu)
        factor = scale.float().reciprocal()
    elif not torch.isfinite(factor).all():
        raise ValueError("FP32 calibration multiplier overflow")
    normalized = tiles * factor[:, None, :, None]
    values = normalized.reshape(padded.shape)[:m, :n]
    packed = values.clamp(-limit, limit).to(torch.float8_e4m3fn).contiguous()
    return FP8Weight(packed, scale, block_size)


def fp8_linear(
    x: torch.Tensor, weight: FP8Weight, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Compare a quantized weight with the ordinary dense projection at x.dtype."""
    return F.linear(x, weight.dequantize(x.dtype), bias)
