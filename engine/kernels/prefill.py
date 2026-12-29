"""Opt-in sm89 prefill kernels.

GDN uses the transformers 5.27.0 Qwen3.5 equations in reference/gdn.py,
joining RHS columns before the triangular solve. PyTorch 2.15.0
torch/nn/attention/bias.py provides a lower-right causal bias for cached
prefixes and dispatches to compatible SDPA kernels (including FlashAttention).
"""

from functools import partial

import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from engine.kernels.reference.attention import attention as reference
from engine.kernels.reference.gdn import gdn_chunk
from engine.kernels.registry import FAST_PREFILL, register

combined_gdn = register("gdn_chunk", impl=FAST_PREFILL, arch={"sm89"})(
    partial(gdn_chunk, combined_solve=True)
)


@register("attention", impl=FAST_PREFILL, arch={"sm89"})
def offset_attention(q, k, v, scale, q_start):
    """Avoid materializing a repeated KV tensor and dense mask on the fast path."""
    if not q_start or len(q) == 1 or len(k) != len(q) + q_start:
        return reference(q, k, v, scale, q_start)
    out = F.scaled_dot_product_attention(
        *(x.transpose(0, 1)[None] for x in (q, k, v)),
        attn_mask=causal_lower_right(len(q), len(k)),
        scale=scale,
        enable_gqa=q.shape[1] != k.shape[1],
    )
    return out[0].transpose(0, 1).contiguous()
