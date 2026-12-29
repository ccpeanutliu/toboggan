# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Qwen3.8-27B（以及同架構的 Qwen3.5 系列，model_type qwen3_5）的 model file。

結構來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5TextModel`、
`Qwen3_5DecoderLayer`、`Qwen3_5MLP`、`Qwen3_5ForCausalLM`。只有文字部分；vision encoder 與 MTP 不在這裡
（MTP 是 M6）。

邊界規則（計畫第 5 節）：運算只透過 `K.<op>`；不知道 batching 與記憶體配置，只吃 Batch 與 CacheView。
模組與參數的名稱和 checkpoint 相同（去掉 `model.` 或 `model.language_model.` 前綴），
`tools/layerdiff` 靠這些模組名稱掛 hook。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.cache.spec import CacheSpec, StateShape
from engine.cache.view import CacheView
from engine.core.sequence import Batch
from engine.kernels.reference.gdn import CHUNK_SIZE
from engine.kernels.reference.rope import inv_freq as rope_inv_freq
from engine.kernels.registry import Kernels
from engine.models.config import Qwen3_8Config
from engine.models.layers.attention import GatedAttention
from engine.models.layers.common import Weight
from engine.models.layers.gdn import GatedDeltaNet
from engine.models.layers.request_ops import RequestOps


class Embedding(Weight):
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight)


class RMSNorm(Weight):
    def __init__(self, dim: int, eps: float, K: Kernels):
        super().__init__(dim)
        self.eps = eps
        self.K = K

    def forward(self, x: torch.Tensor, ops: RequestOps | None = None) -> torch.Tensor:
        norm = self.K.rms_norm if ops is None else ops.rms_norm
        return norm(x, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, K: Kernels):
        super().__init__()
        self.K = K
        self.gate_proj = Weight(cfg.intermediate_size, cfg.hidden_size)
        self.up_proj = Weight(cfg.intermediate_size, cfg.hidden_size)
        self.down_proj = Weight(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor, ops: RequestOps | None = None) -> torch.Tensor:
        linear = F.linear if ops is None else ops.linear
        h = self.K.silu_and_mul(linear(x, self.gate_proj.weight), linear(x, self.up_proj.weight))
        return linear(h, self.down_proj.weight)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, layer_idx: int, K: Kernels):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = cfg.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(cfg, layer_idx, K)
        else:
            self.self_attn = GatedAttention(cfg, layer_idx, K)
        self.mlp = MLP(cfg, K)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, K)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, K)

    def forward(
        self,
        x: torch.Tensor,
        segments: list[tuple[int, int]],
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: CacheView,
        is_prefill: bool,
        ops: RequestOps | None = None,
    ) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x, ops)
        if self.is_linear:
            h = self.linear_attn(h, segments, cache, is_prefill, ops)
        else:
            h = self.self_attn(h, segments, cos, sin, cache, ops)
        x = residual + h
        residual = x
        return residual + self.mlp(self.post_attention_layernorm(x, ops), ops)


class Qwen3_8ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen3_8Config, K: Kernels, *, request_local: bool = False):
        super().__init__()
        self.cfg = cfg
        self.request_local = request_local
        self.decode_graphs = None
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
    def prefill_alignment(self) -> int:
        # Preserve reference GDN chunk boundaries in low precision. Splitting
        # even 7 BF16 tokens into 4 + 3 changed a greedy output on sm89.
        return CHUNK_SIZE if self.dtype in (torch.float16, torch.bfloat16) else 1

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

    def forward(self, batch: Batch, cache: CacheView, all_positions: bool = False) -> torch.Tensor:
        """回傳每條 sequence 最後位置的 hidden [num_seqs, hidden]（已過 final norm）。

        all_positions 時回傳全部位置 [total_tokens, hidden]（layerdiff 用，只能一條 sequence）。
        """
        cu = batch.cu_seqlens.tolist()
        segments = [(cu[i], cu[i + 1]) for i in range(batch.num_seqs)]
        if all_positions and len(segments) != 1:
            raise ValueError("all_positions 只能用在單一 sequence")
        if cache.broken:
            raise ValueError("這個 cache 在之前的 forward 中途失敗過，state 不完整，不能再用")
        if len(cache.starts) != len(segments):
            raise ValueError(
                f"batch 有 {len(segments)} 條 sequence，cache 有 {len(cache.starts)} 條"
            )
        positions = batch.positions.tolist()
        for i, (a, b) in enumerate(segments):
            n, start = b - a, cache.starts[i]
            if n < 1:
                raise ValueError(f"第 {i} 條 sequence 沒有 token")
            if not batch.is_prefill and n != 1:
                raise ValueError(
                    f"decode batch 每條 sequence 只能有 1 個 token，第 {i} 條有 {n} 個"
                )
            if positions[a] != start or positions[b - 1] != start + n - 1:
                # GDN 的 state 只能往前走，不能回到之前的位置（回滾要用 CacheManager.restore_state）
                raise ValueError(
                    f"第 {i} 條 sequence 從位置 {positions[a]} 開始，但 cache 已經有 {start} 個位置"
                )
            if start + n > cache.capacity(i):
                raise ValueError(
                    f"第 {i} 條 sequence 的 cache 只能放 {cache.capacity(i)} 個位置，"
                    f"這個 batch 要寫到第 {start + n} 個"
                )
        ops = None
        if self.request_local and len(segments) > 1:
            ops = RequestOps(self.K, tuple(b - a for a, b in segments))
        try:
            x = self.embed_tokens(batch.input_ids)
            cos, sin = self.K.rope_cos_sin(batch.positions, self.inv_freq, x.dtype)
            graphs = self.decode_graphs
            if graphs is not None and not batch.is_prefill and len(segments) in graphs.sizes:
                x = graphs.run(self.layers, x, segments, cos, sin, cache, ops)
            else:
                for layer in self.layers:
                    x = layer(x, segments, cos, sin, cache, batch.is_prefill, ops)
        except BaseException:
            # 前面幾層的 GDN state 已經就地更新了，重試會把同一段 token 套用兩次
            cache.broken = True
            raise
        cache.forward_done([b - a for a, b in segments])
        if not all_positions:
            x = x[[b - 1 for _, b in segments]]
        # 此時每條只留下最後一列。單條 all_positions 不切。
        last = None if ops is None else RequestOps(self.K, (1,) * len(segments))
        return self.norm(x, last)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.cfg.tie_word_embeddings else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.request_local and hidden.shape[0] > 1:
            return RequestOps(self.K, (1,) * hidden.shape[0]).linear(hidden, self.lm_head_weight)
        return F.linear(hidden, self.lm_head_weight)
