# Adapted from Hugging Face transformers 5.27.0, with changes (THIRD_PARTY.md).
# Copyright 2026 the HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Muse Glimmer text math on flattened tokens, with attention supplied by the caller.

Source: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py,
MuseGlimmerRMSNorm, MuseGlimmerTextNormedEmbedding, MuseGlimmerTextAttention,
MuseGlimmerTextDecoderLayer and MuseGlimmerForConditionalGeneration.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from engine.kernels.reference.mlp import silu_and_mul
from engine.kernels.reference.norm import rms_norm as centered_rms_norm
from engine.kernels.reference.rope import apply_rope, inv_freq, rope_cos_sin
from engine.loader.muse import MuseWeights


def rms_norm(x: Tensor, weight: Tensor | None, eps: float) -> Tensor:
    """Embedding and Q/K use no weight. The final norm uses weight directly."""
    y = x.float()
    y = y * torch.pow(y.pow(2).mean(dim=-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        y = y * weight.float()
    return y.type_as(x)


class MuseOps:
    def __init__(self, weights: MuseWeights):
        self.cfg = weights.cfg
        self.state = weights.state
        # Keep FP32 frequencies, matching HF from_pretrained(dtype=...) even in BF16.
        self.inv_freq = inv_freq(self.cfg.head_dim, 1.0, self.cfg.rope_parameters["rope_theta"]).to(
            self.state["embed_tokens.weight"].device
        )

    def embed(self, ids: Tensor) -> Tensor:
        x = F.embedding(ids, self.state["embed_tokens.weight"])
        return rms_norm(x, None, self.cfg.rms_norm_eps)

    def _input_norm(self, layer: int, x: Tensor) -> Tensor:
        return centered_rms_norm(
            x, self.state[f"layers.{layer}.input_layernorm.weight"], self.cfg.rms_norm_eps
        )

    def qkv(self, layer: int, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return [tokens, heads, head_dim] projections, K already rotated for caching."""
        if positions.shape != (x.shape[0],):
            raise ValueError("expected one position per token")
        normalized = self._input_norm(layer, x)
        cfg = self.cfg

        def project(name: str) -> Tensor:
            weight = self.state[f"layers.{layer}.self_attn.{name}_proj.weight"]
            return F.linear(normalized, weight).unflatten(-1, (-1, cfg.head_dim))

        q = rms_norm(project("q"), None, cfg.rms_norm_eps) * cfg.qk_scale_factor
        k = rms_norm(project("k"), None, cfg.rms_norm_eps)
        if cfg.layer_rope_theta[layer]:
            cos, sin = rope_cos_sin(positions, self.inv_freq, x.dtype)
            q, k = apply_rope(q, k, cos, sin)
        return q, k, project("v")

    def combine(self, projected: Tensor) -> Tensor:
        """Row-parallel workers sum the partial projection before normalization."""
        return projected

    def finish(self, layer: int, x: Tensor, attention_output: Tensor) -> Tensor:
        """Gate the ungated [tokens, heads, head_dim] result and finish both residuals."""
        cfg = self.cfg
        if attention_output.shape != (x.shape[0], cfg.num_attention_heads, cfg.head_dim):
            raise ValueError("expected attention output [tokens, heads, head_dim]")

        def weight(name: str) -> Tensor:
            return self.state[f"layers.{layer}.{name}.weight"]

        # HF gates from the normalized input, not the residual. Recompute it to
        # avoid holding the full normalized prompt across attention.
        gate = F.linear(self._input_norm(layer, x), weight("self_attn.gate_proj"))
        gated = attention_output.flatten(1) * torch.sigmoid(gate)
        projected = self.combine(F.linear(gated, weight("self_attn.o_proj")))
        x = x + centered_rms_norm(projected, weight("post_attention_layernorm"), cfg.post_norm_eps)
        hidden = centered_rms_norm(x, weight("pre_feedforward_layernorm"), cfg.rms_norm_eps)
        activated = silu_and_mul(
            F.linear(hidden, weight("mlp.gate_proj")), F.linear(hidden, weight("mlp.up_proj"))
        )
        down = self.combine(F.linear(activated, weight("mlp.down_proj")))
        return x + centered_rms_norm(down, weight("post_feedforward_layernorm"), cfg.post_norm_eps)

    def final(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.state["norm.weight"], self.cfg.rms_norm_eps)

    def logits(self, final: Tensor) -> Tensor:
        scores = F.linear(final, self.state["lm_head.weight"]) * self.cfg.output_multiplier
        cap = self.cfg.final_logit_softcapping
        return torch.tanh(scores / cap) * cap
