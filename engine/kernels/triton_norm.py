"""M4 的選用實驗。規格見 reference/norm.py，對應 transformers 5.27.0
models/qwen3_5/modeling_qwen3_5.py 的 Qwen3_5RMSNorm。只融合二維 hidden states。
"""

import torch
import triton
import triton.language as tl

from engine.kernels.reference.norm import rms_norm as reference
from engine.kernels.registry import TRITON_RMS_NORM, register


@triton.jit
def _fold(x):
    if x.numel > 32:
        left, right = tl.split(tl.trans(tl.reshape(x, (2, x.numel // 2))))
        return left + right
    else:
        return x


@triton.jit
def _rms_norm(x, weight, out, eps, lanes: tl.constexpr):
    # 按 PyTorch 2.15 CUDA Reduce.cuh 的連續 fp32 mean 順序加總。
    # 每組四個元素先各自累加，再從左至右加成一個值，最後對半歸約。
    row = tl.program_id(0) * 1024
    offsets = tl.arange(0, lanes * 4)
    squares = tl.full((lanes * 4,), 0.0, tl.float32)
    for i in tl.static_range(256 // lanes):
        v = tl.load(x + row + i * lanes * 4 + offsets).to(tl.float32)
        squares += v * v
    even, odd = tl.split(tl.reshape(squares, (lanes, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    sums = a + b + c + d
    # 最多 256 組，先折至一個 warp，避免一般跨 warp 歸約改變捨入。
    sums32 = _fold(_fold(_fold(sums)))
    variance = tl.sum(sums32, axis=0) / 1024.0
    col = tl.arange(0, 1024)
    values = tl.load(x + row + col).to(tl.float32)
    w = tl.load(weight + col).to(tl.float32)
    normalized = values * tl.rsqrt(variance + eps)
    tl.store(out + row + col, normalized * (1.0 + w))


@register("rms_norm", impl=TRITON_RMS_NORM, arch={"sm89"})
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """只在有實測的推論路徑融合。Q/K 的三維張量、特殊 layout 及梯度運算沿用 reference。"""
    if (
        not x.is_cuda
        or x.ndim != 2
        or not 0 < x.numel() < 2**31
        or x.shape[1] != 1024
        or weight.shape != (x.shape[1],)
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return reference(x, weight, eps)
    rows = x.shape[0]
    # 512 threads，依列數分成 2、4、8 或 16 組，每組至少一個 warp。
    lanes = 256 if rows < 4 else 128 if rows < 8 else 64 if rows < 16 else 32
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _rms_norm[(rows,)](x, weight, out, eps, lanes, num_warps=1, enable_fp_fusion=False)
    return out
