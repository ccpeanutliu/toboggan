# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""RMSNorm 的 reference 實作。

來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5RMSNorm` 與 `Qwen3_5RMSNormGated`。
dtype 轉換的位置照抄，bf16 下的捨入才會和 HF 一致。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.kernels.registry import register


@register("rms_norm")
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Zero-centered RMSNorm：乘的是 (1 + weight)，不是 weight。在 fp32 算完才轉回輸入的 dtype。"""
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    return out.type_as(x)


@register("rms_norm_gated")
def rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """GDN 輸出用的 gated RMSNorm：先 normalize（乘 weight，不是 1 + weight），再乘 silu(gate)。"""
    dtype = x.dtype
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * out.to(dtype)
    out = out * F.silu(gate.float())
    return out.to(dtype)
