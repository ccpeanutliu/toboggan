# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""Gated DeltaNet（GDN）的 reference 實作：causal conv1d、chunk 版的 prefill、單步的 decode。

來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py`
  - `causal_conv1d_fn`、`causal_conv1d_update`
  - `torch_chunk_gated_delta_rule`（chunk 版，prefill 用）
  - `torch_recurrent_gated_delta_rule`（逐 token 遞迴，decode 用）
  - `l2norm`
演算法與 dtype 轉換照抄，只把 batch 維度拿掉：輸入是單一 sequence 的 [T, heads, dim]。
原始碼的授權見 THIRD_PARTY.md。

State 的形狀（每個 GDN 層各一份）：
  - conv state：[conv_dim, kernel_size - 1]，模型的 dtype，存的是 conv 之前的 qkv 投影
  - recurrent state：[num_v_heads, k_head_dim, v_head_dim]，fp32
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.kernels.registry import HF_CONV, register

CHUNK_SIZE = 64


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


@register("causal_conv1d")
def causal_conv1d(
    x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv1d 加 silu。prefill 與 decode 共用。

    x [T, C]；weight [C, K]；state [C, K-1] 是前面 K-1 個位置的輸入（開頭是 0）。
    回傳 (輸出 [T, C]、新的 state [C, K-1])。

    HF 用 `F.conv1d(groups=C)`；在 CPU 上它會拆成 C 次小卷積，非常慢。這裡用 unfold 加乘加，
    在 fp32 累加後轉回 weight 的 dtype，和 conv kernel 在 fp32 累加的行為一致。
    """
    k = weight.shape[-1]
    seq = torch.cat([state.to(weight.dtype), x.t().to(weight.dtype)], dim=-1)  # [C, K-1+T]
    windows = seq.unfold(1, k, 1)  # [C, T, K]
    out = (windows.float() * weight.float()[:, None, :]).sum(-1).to(weight.dtype)  # [C, T]
    out = F.silu(out)
    new_state = seq[:, -(k - 1) :].to(state.dtype)
    return out.t().to(x.dtype), new_state


@register("causal_conv1d", impl=HF_CONV, arch={"sm89"})
def hf_conv1d(
    x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers 5.27.0 Qwen3.5 causal_conv1d_update，沿用本引擎 K-1 格歷史。

    與上面的 unfold 版相同，呼叫端負責寫回狀態。用顯式歷史補足左側，
    讓 prefill 和 decode 都走分組卷積，避免 GPU 上手動加總的捨入差異。
    """
    seq = torch.cat((state, x.t()), dim=-1).to(weight.dtype)
    y = F.conv1d(seq.unsqueeze(0), weight.unsqueeze(1), groups=weight.shape[0])
    return F.silu(y[0]).t().to(x.dtype), seq[:, x.size(0) :].to(state.dtype)


def _expand_kv_heads(q: torch.Tensor, k: torch.Tensor, num_v_heads: int):
    # 每個 q/k head 對應 num_v_heads // num_k_heads 個連續的 value head
    num_k_heads = k.shape[-2]
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=-2)
        k = k.repeat_interleave(rep, dim=-2)
    return q, k


@register("gdn_chunk")
def gdn_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    use_qk_l2norm: bool = True,
    chunk_size: int = CHUNK_SIZE,
    *,
    combined_solve: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk 版的 gated delta rule（prefill）。

    q、k [T, Hk, Dk]；v [T, Hv, Dv]；g（log 空間的 decay，<= 0）與 beta [T, Hv]；
    initial_state [Hv, Dk, Dv] 或 None（全 0）。回傳 (輸出 [T, Hv, Dv]（q 的 dtype）、最後的 state（fp32）)。
    """
    initial_dtype = q.dtype
    seq_len = k.shape[0]
    num_v_heads, v_head_dim = v.shape[-2:]
    k_head_dim = k.shape[-1]
    q, k = _expand_kv_heads(q, k, num_v_heads)

    # [1, heads, T, ...]，全部轉 fp32
    q, k, v, beta, decay = (
        x.transpose(0, 1)[None].to(torch.float32, memory_format=torch.contiguous_format)
        for x in (q, k, v, beta, g)
    )
    if use_qk_l2norm:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)
    q = q * (q.shape[-1] ** -0.5)

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (q, k, k_beta, v_beta)
    )
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)

    cum_decay = decay.cumsum(dim=3)
    pairwise = (
        (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    )
    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    if combined_solve:
        # Both RHS blocks have the same unit triangular coefficient matrix.
        rhs = torch.cat((v_beta, decayed_k_beta), dim=-1)
        solved = torch.linalg.solve_triangular(ut_system, rhs, upper=False, unitriangular=True)
        new_values, k_cumdecay = solved.split((v_head_dim, k_head_dim), dim=-1)
    else:
        new_values = torch.linalg.solve_triangular(
            ut_system, v_beta, upper=False, unitriangular=True
        )
        k_cumdecay = torch.linalg.solve_triangular(
            ut_system, decayed_k_beta, upper=False, unitriangular=True
        )

    if initial_state is None:
        state = torch.zeros(
            (1, num_v_heads, k_head_dim, v_head_dim), dtype=new_values.dtype, device=q.device
        )
    else:
        state = initial_state[None].to(new_values)
    out = torch.zeros_like(new_values)

    q = q * cum_decay.exp().unsqueeze(-1)
    k = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for i in range(new_values.shape[2]):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(1, num_v_heads, -1, v_head_dim)[:, :, :seq_len]
    out = out[0].transpose(0, 1).to(initial_dtype, memory_format=torch.contiguous_format)
    return out, state[0]


@register("gdn_decode_step")
def gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐 token 遞迴的 gated delta rule（decode）。形狀同 gdn_chunk，T 通常是 1；state 不可為 None。"""
    initial_dtype = q.dtype
    num_v_heads = v.shape[-2]
    q, k = _expand_kv_heads(q, k, num_v_heads)
    # [heads, T, ...]，全部轉 fp32
    q, k, v, beta, decay = (
        x.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (q, k, v, beta, g)
    )
    if use_qk_l2norm:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)
    q = q / (q.shape[-1] ** 0.5)

    state = state.to(v)
    out = torch.zeros_like(v)
    for i in range(v.shape[1]):
        q_t, k_t, v_t = q[:, i], k[:, i], v[:, i]
        state = state * decay[:, i].exp()[..., None, None]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(0, 1).contiguous().to(initial_dtype), state
