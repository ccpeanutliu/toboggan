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
"""Muse Glimmer causal grouped-query attention on one contiguous sequence.

Sources: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py
(repeat_kv and eager_attention_forward), masking_utils.py (sliding_window_overlay).
Flattened tokens, inference only, with bounded query blocks instead of a full
[tokens, tokens] score matrix per head.
"""

import torch
from torch import Tensor

_QUERY_BLOCK = 256


def _block(
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    first: int,
    key_positions: Tensor | None,
    window: int | None,
) -> Tensor:
    # Shift both position axes by the start of the supplied KV span. No absolute
    # position is needed here: RoPE was already applied before caching.
    scores = (
        torch.matmul(queries.transpose(0, 1), keys.transpose(-2, -1)) * queries.shape[-1] ** -0.5
    )
    if key_positions is not None:
        positions = torch.arange(first, first + len(queries), device=queries.device)[:, None]
        allowed = key_positions <= positions
        if window is not None:
            allowed &= key_positions > positions - window
        scores.masked_fill_(~allowed, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(queries.dtype)
    return torch.matmul(probs, values).transpose(0, 1)


def muse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    start: int,
    window: int | None,
    skip_visible_mask: bool = False,
) -> Tensor:
    """Return [T, H, D] attention for queries at absolute positions start..start+T-1.

    K and V are [S, KV, D] in position order, ending at the last query.
    Global attention requires the complete prefix. A window includes the current
    position, so local attention requires only the preceding window-1 tokens.
    """
    if type(start) is not int or start < 0:
        raise ValueError("start must be a nonnegative integer")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("window must be a positive integer or None")
    if (
        q.ndim != 3
        or k.ndim != 3
        or k.shape != v.shape
        or not q.numel()
        or not k.numel()
        or q.shape[-1] != k.shape[-1]
        or q.shape[1] % k.shape[1]
    ):
        raise ValueError("expected compatible [tokens, heads, head_dim] Muse Q/K/V")
    if (
        q.dtype not in (torch.float32, torch.bfloat16)
        or not q.dtype == k.dtype == v.dtype
        or not q.device == k.device == v.device
    ):
        raise ValueError("expected matching FP32 or BF16 Q/K/V on the same device")
    history = len(k) - len(q)
    required = start if window is None else min(start, window - 1)
    if not required <= history <= start:
        raise ValueError(f"expected {required}..{start} preceding KV entries, got {history}")

    groups = q.shape[1] // k.shape[1]
    keys, values = (x.transpose(0, 1).repeat_interleave(groups, dim=0) for x in (k, v))
    # Exactly one query sees the entire supplied span only when all keys
    # are within its window. A contiguous cache may still contain older keys.
    if skip_visible_mask and len(q) == 1 and (window is None or len(k) <= window):
        return _block(q, keys, values, history, None, window).contiguous()
    key_positions = torch.arange(len(k), device=q.device)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    for offset in range(0, len(q), _QUERY_BLOCK):
        batch = slice(offset, offset + _QUERY_BLOCK)
        out[batch] = _block(q[batch], keys, values, history + offset, key_positions, window)
    return out
