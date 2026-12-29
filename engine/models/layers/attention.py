# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Gated attention 層（Qwen3.5 / Qwen3.8 的 full_attention）。

來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5Attention.forward`：
q_proj 輸出 query 與 gate 兩半（逐 head 交錯），q、k 各自做 RMSNorm 再加 partial RoPE，
attention 輸出乘上 sigmoid(gate) 後進 o_proj。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.cache.view import CacheView
from engine.kernels.registry import Kernels
from engine.models.config import Qwen3_8Config
from engine.models.layers.common import Weight
from engine.models.layers.request_ops import RequestOps


class GatedAttention(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, layer_idx: int, K: Kernels):
        super().__init__()
        self.K = K
        self.layer_idx = layer_idx
        self.eps = cfg.rms_norm_eps
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        h = cfg.hidden_size
        self.q_proj = Weight(self.num_heads * self.head_dim * 2, h)
        self.k_proj = Weight(self.num_kv_heads * self.head_dim, h)
        self.v_proj = Weight(self.num_kv_heads * self.head_dim, h)
        self.o_proj = Weight(h, self.num_heads * self.head_dim)
        self.q_norm = Weight(self.head_dim)
        self.k_norm = Weight(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        segments: list[tuple[int, int]],
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: CacheView,
        ops: RequestOps | None = None,
    ) -> torch.Tensor:
        """x [total_tokens, hidden]：batch 裡所有 sequence 攤平；segments[i] 是第 i 條在 x 裡的範圍。

        預設投影一次算完全部 token；attention 逐條 sequence 做（每條讀自己的 KV）。
        """
        K = self.K
        linear = F.linear if ops is None else ops.linear
        norm = K.rms_norm if ops is None else ops.rms_norm
        T = x.shape[0]
        q, gate = torch.chunk(
            linear(x, self.q_proj.weight).view(T, self.num_heads, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(T, -1)
        q = norm(q, self.q_norm.weight, self.eps)
        k = norm(
            linear(x, self.k_proj.weight).view(T, self.num_kv_heads, self.head_dim),
            self.k_norm.weight,
            self.eps,
        )
        v = linear(x, self.v_proj.weight).view(T, self.num_kv_heads, self.head_dim)
        q, k = K.apply_rope(q, k, cos, sin)

        outs = []
        for i, (a, b) in enumerate(segments):
            k_all, v_all = cache.append_kv(self.layer_idx, i, k[a:b], v[a:b])
            outs.append(K.attention(q[a:b], k_all, v_all, self.scale, cache.starts[i]))
        out = torch.cat(outs) if len(outs) > 1 else outs[0]
        out = out.reshape(T, -1) * torch.sigmoid(gate)
        return linear(out, self.o_proj.weight)
