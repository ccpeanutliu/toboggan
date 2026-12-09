# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Gated DeltaNet 層（Qwen3.5 / Qwen3.8 的 linear_attention）。

來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5GatedDeltaNet.forward`。
參數名稱和 checkpoint 相同，運算全部透過 kernel registry。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.cache.contiguous import GdnState
from engine.kernels.registry import Kernels
from engine.models.config import Qwen3_8Config
from engine.models.layers.common import Weight


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, K: Kernels):
        super().__init__()
        self.K = K
        self.eps = cfg.rms_norm_eps
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = cfg.linear_key_dim
        self.value_dim = cfg.linear_value_dim
        h = cfg.hidden_size
        self.in_proj_qkv = Weight(cfg.conv_dim, h)
        self.in_proj_z = Weight(self.value_dim, h)
        self.in_proj_b = Weight(self.num_v_heads, h)
        self.in_proj_a = Weight(self.num_v_heads, h)
        self.conv1d = Weight(cfg.conv_dim, 1, cfg.conv_kernel_size)
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads), requires_grad=False)
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads), requires_grad=False)
        self.norm = Weight(self.head_v_dim)
        self.out_proj = Weight(h, self.value_dim)

    def forward(self, x: torch.Tensor, state: GdnState, is_prefill: bool) -> torch.Tensor:
        """x [T, hidden]；就地更新 state。"""
        K = self.K
        T = x.shape[0]
        mixed_qkv = F.linear(x, self.in_proj_qkv.weight)
        z = F.linear(x, self.in_proj_z.weight).reshape(T, self.num_v_heads, self.head_v_dim)
        b = F.linear(x, self.in_proj_b.weight)
        a = F.linear(x, self.in_proj_a.weight)

        mixed_qkv, new_conv = K.causal_conv1d(mixed_qkv, self.conv1d.weight[:, 0, :], state.conv)
        state.conv.copy_(new_conv)
        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(T, self.num_k_heads, self.head_k_dim)
        k = k.reshape(T, self.num_k_heads, self.head_k_dim)
        v = v.reshape(T, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        # A_log、a 轉 fp32 再算（HF 的註解：fp16 下不轉的話 A 可能變成 -inf）
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if is_prefill:
            out, new_state = K.gdn_chunk(q, k, v, g, beta, state.recurrent)
        else:
            out, new_state = K.gdn_decode_step(q, k, v, g, beta, state.recurrent)
        state.recurrent.copy_(new_state)

        out = K.rms_norm_gated(
            out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
            self.norm.weight,
            self.eps,
        )
        return F.linear(out.reshape(T, -1), self.out_proj.weight)
