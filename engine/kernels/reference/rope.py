# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Partial RoPE 的 reference 實作。

來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5TextRotaryEmbedding` 與
`apply_rotary_pos_emb`。

Qwen3.5/3.8 的 config 是 interleaved mrope（`mrope_section`），但純文字輸入時 T、H、W 三組 position id
完全相同，`recomposition_frequencies` 把三組交錯拼回去的結果就等於一般的一維 RoPE。這個 engine 只服務純文字
（計畫的非目標排除了多模態），所以這裡只實作一維的版本。
"""

from __future__ import annotations

import torch

from engine.kernels.registry import register


def inv_freq(head_dim: int, partial_rotary_factor: float, theta: float) -> torch.Tensor:
    """和 HF `compute_default_rope_parameters` 相同的算法與 dtype（fp32）。"""
    dim = int(head_dim * partial_rotary_factor)
    # 明確放在 CPU：模型在 meta device 上建構時，這個值仍然要是真的數字
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim))


@register("rope_cos_sin")
def rope_cos_sin(
    positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [T] → cos、sin [T, rotary_dim]，在 fp32 算完再轉成模型的 dtype。"""
    freqs = positions[:, None].float() * inv_freq.to(device=positions.device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@register("apply_rope")
def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [T, H, D]、k [T, KV, D]；只轉前 rotary_dim 維，其餘原樣接回去。"""
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    rot = cos.shape[-1]
    out = []
    for x in (q, k):
        x_rot, x_pass = x[..., :rot], x[..., rot:]
        x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
        out.append(torch.cat((x_rot, x_pass), dim=-1))
    return out[0], out[1]
