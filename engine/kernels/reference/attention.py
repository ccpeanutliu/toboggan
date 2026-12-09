# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Causal attention（含 GQA）的 reference 實作。

來源：transformers 5.27.0 `integrations/sdpa_attention.py` 的 `sdpa_attention_forward`。HF 在沒有 mask 時用
`is_causal` 與 `enable_gqa`，這裡在同樣的情況用同樣的參數，數值才會一致。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.kernels.registry import register


@register("attention")
def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, q_start: int
) -> torch.Tensor:
    """單一 sequence 的 causal attention。

    q [Tq, H, D] 是位置 q_start .. q_start+Tq-1 的 query；k、v [Tk, KV, D] 是位置 0 .. Tk-1 的 key 與
    value，Tk 必須等於 q_start + Tq。回傳 [Tq, H, D]。
    """
    tq, tk = q.shape[0], k.shape[0]
    if tk != q_start + tq:
        raise ValueError(f"key 長度 {tk} 不等於 q_start {q_start} + query 長度 {tq}")
    heads, kv_heads = q.shape[1], k.shape[1]
    qh, kh, vh = (x.transpose(0, 1)[None] for x in (q, k, v))  # [1, heads, T, D]
    if tq == tk or tq == 1:
        # 整段 prefill 用 is_causal；單一 query 看得到全部的 key，不需要 mask
        out = F.scaled_dot_product_attention(
            qh, kh, vh, scale=scale, is_causal=tq > 1, enable_gqa=heads != kv_heads
        )
    else:
        # 接在已有 cache 後面的多個 query（M2 的分段 prefill、MTP 驗證）：需要錯位的 causal mask
        rep = heads // kv_heads
        kh = kh.repeat_interleave(rep, dim=1)
        vh = vh.repeat_interleave(rep, dim=1)
        q_pos = torch.arange(q_start, q_start + tq, device=q.device)
        mask = torch.arange(tk, device=q.device)[None, :] <= q_pos[:, None]
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=scale)
    return out[0].transpose(0, 1).contiguous()
