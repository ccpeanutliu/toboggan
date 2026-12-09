# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Qwen3.8-27B（以及同架構的 Qwen3.5 系列，model_type qwen3_5）的 model file。

結構來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5TextModel`、
`Qwen3_5DecoderLayer`、`Qwen3_5MLP`、`Qwen3_5ForCausalLM`。只有文字部分；vision encoder 與 MTP 不在這裡
（MTP 是 M6）。

邊界規則（計畫第 5 節）：運算只透過 `K.<op>`；不知道 batching 與記憶體配置，只吃 Batch 與 cache。
模組與參數的名稱和 checkpoint 相同（去掉 `model.` 或 `model.language_model.` 前綴），
`tools/layerdiff` 靠這些模組名稱掛 hook。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.cache.contiguous import SequenceCache
from engine.cache.spec import CacheSpec, StateShape
from engine.core.sequence import Batch
from engine.kernels.reference.rope import inv_freq as rope_inv_freq
from engine.kernels.registry import Kernels
from engine.models.config import Qwen3_8Config
from engine.models.layers.attention import GatedAttention
from engine.models.layers.common import Weight
from engine.models.layers.gdn import GatedDeltaNet


class Embedding(Weight):
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight)


class RMSNorm(Weight):
    def __init__(self, dim: int, eps: float, K: Kernels):
        super().__init__(dim)
        self.eps = eps
        self.K = K

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.K.rms_norm(x, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, K: Kernels):
        super().__init__()
        self.K = K
        self.gate_proj = Weight(cfg.intermediate_size, cfg.hidden_size)
        self.up_proj = Weight(cfg.intermediate_size, cfg.hidden_size)
        self.down_proj = Weight(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.K.silu_and_mul(
            F.linear(x, self.gate_proj.weight), F.linear(x, self.up_proj.weight)
        )
        return F.linear(h, self.down_proj.weight)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, layer_idx: int, K: Kernels):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = cfg.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(cfg, K)
        else:
            self.self_attn = GatedAttention(cfg, layer_idx, K)
        self.mlp = MLP(cfg, K)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, K)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, K)

    def forward(
        self,
        x: torch.Tensor,
        start: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: SequenceCache,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        if self.is_linear:
            h = self.linear_attn(h, cache.gdn_state(self.layer_idx), is_prefill)
        else:
            h = self.self_attn(h, start, cos, sin, cache)
        x = residual + h
        residual = x
        return residual + self.mlp(self.post_attention_layernorm(x))


class Qwen3_8ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, K: Kernels):
        super().__init__()
        self.cfg = cfg
        self.K = K
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i, K) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, K)
        if not cfg.tie_word_embeddings:
            self.lm_head = Weight(cfg.vocab_size, cfg.hidden_size)
        # 不是 parameter 也不是 buffer：不在 checkpoint 裡，用到時才搬到 positions 的 device
        self.inv_freq = rope_inv_freq(cfg.head_dim, cfg.partial_rotary_factor, cfg.rope_theta)

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def cache_spec(self) -> CacheSpec:
        cfg = self.cfg
        return CacheSpec(
            kv_layers=cfg.attention_layers,
            kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            kv_dtype=self.dtype,
            state_shapes=[
                StateShape(
                    layer=i,
                    conv=(cfg.conv_dim, cfg.conv_kernel_size - 1),
                    conv_dtype=self.dtype,
                    recurrent=(
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                    ),
                    recurrent_dtype=torch.float32,
                )
                for i in cfg.gdn_layers
            ],
        )

    def new_cache(self, max_tokens: int) -> SequenceCache:
        return SequenceCache(self.cache_spec, max_tokens, self.device)

    def forward(
        self, batch: Batch, cache: SequenceCache, all_positions: bool = False
    ) -> torch.Tensor:
        """回傳最後位置的 hidden [1, hidden]（已過 final norm）；all_positions 時回傳 [T, hidden]。"""
        if batch.num_seqs != 1:
            raise NotImplementedError("M1 只支援單一 sequence；多條 sequence 的 batch 在 M2 加入")
        start = int(batch.positions[0])
        n = batch.input_ids.shape[0]
        if cache.broken:
            raise ValueError("這個 cache 在之前的 forward 中途失敗過，state 不完整，不能再用")
        if start != cache.num_tokens:
            # GDN 的 state 只能往前走，不能回到之前的位置（回滾要用 M2 的 snapshot_state）
            raise ValueError(
                f"batch 從位置 {start} 開始，但 cache 已經有 {cache.num_tokens} 個位置"
            )
        if start + n > cache.max_tokens:
            raise ValueError(
                f"cache 只能放 {cache.max_tokens} 個位置，這個 batch 要寫到第 {start + n} 個"
            )
        try:
            x = self.embed_tokens(batch.input_ids)
            cos, sin = self.K.rope_cos_sin(batch.positions, self.inv_freq, x.dtype)
            for layer in self.layers:
                x = layer(x, start, cos, sin, cache, batch.is_prefill)
        except BaseException:
            # 前面幾層的 GDN state 已經就地更新了，重試會把同一段 token 套用兩次
            cache.broken = True
            raise
        cache.advance(start + n)
        if not all_positions:
            x = x[-1:]
        return self.norm(x)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.cfg.tie_word_embeddings else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.lm_head_weight)
