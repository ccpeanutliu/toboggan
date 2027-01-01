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
"""Text-only Muse Glimmer 1.5 inference, with one numerical path per request.

Reference: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py,
MuseGlimmerModel, MuseGlimmerTextModel and MuseGlimmerForConditionalGeneration. The model uses
only Toboggan's reference operators and its own KV cache during inference.
"""

from copy import copy

import torch
from torch import Tensor

from engine.cache.muse import MuseCacheManager, muse_cache_spec
from engine.cache.view import CacheView
from engine.core.sequence import Batch
from engine.kernels.reference.muse import MuseOps
from engine.kernels.reference.muse_attention import muse_attention
from engine.loader.muse import MUSE_MEDIA_IDS, MuseWeights


class MuseForCausalLM:
    cache_manager_cls = MuseCacheManager
    request_local = True
    prefill_alignment = 1

    def __init__(self, weights: MuseWeights, *, skip_visible_mask: bool = False):
        self.skip_visible_mask = skip_visible_mask
        self.cfg = copy(weights.cfg)
        # generation_config.json at Meta 4bc2b405 and its frozen tiny mapping.
        # EOS and end-of-turn stop generation. End-of-message alone does not.
        if (self.cfg.vocab_size, self.cfg.eos_token_id) == (256, 2):
            self.eos_token_ids = (2, 3)
        elif (self.cfg.vocab_size, self.cfg.eos_token_id) == (202048, 200001):
            self.eos_token_ids = (200001, 200008)
        else:
            raise ValueError("unknown Muse vocabulary or EOS")
        self.video_id, self.image_id = MUSE_MEDIA_IDS[self.cfg.vocab_size]
        self.cfg.eos_token_ids = self.eos_token_ids
        weight = weights.state["embed_tokens.weight"]
        self.device = weight.device
        self.dtype = weight.dtype
        self.cache_spec = muse_cache_spec(self.cfg, self.dtype)
        self.ops = MuseOps(weights)

    def _segments(self, batch: Batch, cache: CacheView) -> list[tuple[int, int]]:
        if cache.broken:
            raise ValueError("cannot reuse a broken Muse cache")
        if (
            batch.num_seqs < 1
            or batch.num_seqs != len(cache.starts)
            or batch.cu_seqlens.ndim != 1
            or batch.cu_seqlens.dtype not in (torch.int32, torch.int64)
            or batch.input_ids.ndim != 1
            or batch.positions.shape != batch.input_ids.shape
            or any(
                t.dtype not in (torch.int32, torch.int64) or t.device != self.device
                for t in (batch.input_ids, batch.positions)
            )
        ):
            raise ValueError("invalid Muse batch or cache layout")
        cu = batch.cu_seqlens.tolist()
        if cu[0] != 0 or cu[-1] != batch.num_tokens:
            raise ValueError("invalid Muse segment boundaries")
        segments = list(zip(cu[:-1], cu[1:], strict=True))
        positions = batch.positions.tolist()
        for i, (a, b) in enumerate(segments):
            start, count = cache.starts[i], b - a
            if count <= 0 or (not batch.is_prefill and count != 1):
                raise ValueError("invalid Muse prefill or decode length")
            if start < 0 or positions[a:b] != list(range(start, start + count)):
                raise ValueError("Muse positions are not contiguous with the cache")
            if start + count > min(cache.capacity(i), self.cfg.max_position_embeddings):
                raise ValueError("Muse sequence exceeds capacity")
        if any(i < 0 or i >= self.cfg.vocab_size for i in batch.input_ids.tolist()):
            raise ValueError("Muse input ID outside vocabulary")
        return segments

    @torch.inference_mode()
    def forward(
        self,
        batch: Batch,
        cache: CacheView,
        all_positions: bool = False,
        *,
        capture: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Return the final hidden vector per request, or all positions of one request."""
        if (all_positions or capture is not None) and batch.num_seqs != 1:
            raise ValueError("Muse activation capture requires a single request")
        segments = self._segments(batch, cache)
        results = []
        try:
            for i, (a, b) in enumerate(segments):
                # MuseGlimmerModel.forward substitutes ID 0 for media placeholders
                # before lookup, even for generated IDs with no media attached.
                ids = batch.input_ids[a:b]
                media = (ids == self.video_id) | (ids == self.image_id)
                x = self.ops.embed(ids.masked_fill(media, 0))
                if capture is not None:
                    capture["embed"] = x
                for layer, kind in enumerate(self.cfg.layer_types):
                    q, k, v = self.ops.qkv(layer, x, batch.positions[a:b])
                    k, v = cache.append_kv(layer, i, k, v)
                    window = self.cfg.sliding_window if kind == "sliding_attention" else None
                    context = muse_attention(
                        q,
                        k,
                        v,
                        start=cache.starts[i],
                        window=window,
                        skip_visible_mask=self.skip_visible_mask,
                    )
                    x = self.ops.finish(layer, x, context)
                    if capture is not None:
                        capture[f"layer.{layer}"] = x
                final = self.ops.final(x if all_positions or capture is not None else x[-1:])
                if capture is not None:
                    capture["final"] = final
                results.append(final if all_positions else final[-1:])
            output = torch.cat(results) if len(results) > 1 else results[0]
            cache.forward_done([b - a for a, b in segments])
        except BaseException:
            # Earlier layers may have already overwritten a ring. Replay from scratch.
            cache.broken = True
            raise
        return output

    @torch.inference_mode()
    def logits(self, hidden: Tensor, *, all_positions: bool = False) -> Tensor:
        """Batched decode keeps the same single-row projection as standalone decoding."""
        if hidden.ndim != 2 or not len(hidden) or hidden.shape[1] != self.cfg.hidden_size:
            raise ValueError("expected nonempty [positions, hidden_size] Muse activations")
        if all_positions or len(hidden) == 1:
            return self.ops.logits(hidden)
        return torch.cat([self.ops.logits(row) for row in hidden.split(1)])
