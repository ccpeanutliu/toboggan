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

from engine.cache.view import CacheView
from engine.kernels.registry import Kernels
from engine.models.config import Qwen3_8Config
from engine.models.layers.common import Weight
from engine.models.layers.request_ops import RequestOps


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, layer_idx: int, K: Kernels):
        super().__init__()
        self.K = K
        self.layer_idx = layer_idx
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

    def forward(
        self,
        x: torch.Tensor,
        segments: list[tuple[int, int]],
        cache: CacheView,
        is_prefill: bool,
        ops: RequestOps | None = None,
    ) -> torch.Tensor:
        """x [total_tokens, hidden]：batch 裡所有 sequence 攤平。就地更新每條 sequence 的 state。

        預設投影與 gated norm 一次算完全部 token；conv 與 delta rule 逐條 sequence 做（每條有自己的 state）。
        """
        K = self.K
        linear = F.linear if ops is None else ops.linear
        gated_norm = K.rms_norm_gated if ops is None else ops.rms_norm_gated
        T = x.shape[0]
        mixed_qkv = linear(x, self.in_proj_qkv.weight)
        z = linear(x, self.in_proj_z.weight).reshape(T, self.num_v_heads, self.head_v_dim)
        b = linear(x, self.in_proj_b.weight)
        a = linear(x, self.in_proj_a.weight)
        beta = b.sigmoid()
        # A_log、a 轉 fp32 再算（HF 的註解：fp16 下不轉的話 A 可能變成 -inf）
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        conv_w = self.conv1d.weight[:, 0, :]

        outs = []
        for i, (s, e) in enumerate(segments):
            state = cache.gdn_state(self.layer_idx, i)
            n = e - s
            qkv, new_conv = K.causal_conv1d(mixed_qkv[s:e], conv_w, state.conv)
            state.conv.copy_(new_conv)
            q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(n, self.num_k_heads, self.head_k_dim)
            k = k.reshape(n, self.num_k_heads, self.head_k_dim)
            v = v.reshape(n, self.num_v_heads, self.head_v_dim)
            step = K.gdn_chunk if is_prefill else K.gdn_decode_step
            out, new_state = step(q, k, v, g[s:e], beta[s:e], state.recurrent)
            state.recurrent.copy_(new_state)
            outs.append(out)
        out = torch.cat(outs) if len(outs) > 1 else outs[0]

        out = gated_norm(
            out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
            self.norm.weight,
            self.eps,
        )
        return linear(out.reshape(T, -1), self.out_proj.weight)
