# 部分移植自 vLLM v0.35.0，有修改（見 THIRD_PARTY.md）。
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sampler：每條 sequence 從自己的 logits 取出下一個 token。

處理順序與語意照 vLLM v0.35.0（`vllm/v1/worker/gpu/sample/sampler.py`、`penalties.py`、`min_p.py`、
`vllm/v1/sample/ops/topk_topp_sampler.py`）：
  1. 轉成 fp32
  2. penalty：repetition（prompt 與 output 出現過的 token；正的 logit 除以 penalty、負的乘上），
     presence（output 出現過的 token 減去 penalty）
  3. temperature 為 0 時取 argmax（greedy），以下步驟略過（0 < temperature < 0.01 在 SamplingParams 已調成 0.01）
  4. 除以 temperature
  5. min_p：logit 小於 max + log(min_p) 的拿掉
  6. top-k、top-p（top-p 至少留一個）
  7. 以 Gumbel-max（機率除以指數分布亂數再取 argmax）取樣

和 vLLM 不同的地方：亂數。vLLM 用 seed、位置與 token 算 murmur3 雜湊亂數（gumbel.py）；這裡每條有 seed 的 sequence 用自己的
torch.Generator，沒有 seed 的共用 engine 的 generator。兩者都讓結果和 batch 的組成無關（有 seed 時），
但同一個 seed 產生的 token 和 vLLM 不會相同。

這是 reference 實作：逐條 sequence 算，清楚優先；M4 再做批次版本並對這裡做等價測試。
"""

from __future__ import annotations

import math

import torch

from engine.core.sequence import Sequence


def apply_penalties(logits: torch.Tensor, seq: Sequence) -> torch.Tensor:
    p = seq.sampling
    if p.repetition_penalty != 1.0:
        seen = torch.tensor(sorted(set(seq.token_ids)), dtype=torch.long, device=logits.device)
        vals = logits[seen]
        logits[seen] = torch.where(
            vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty
        )
    if p.presence_penalty != 0.0 and seq.output_ids:
        out = torch.tensor(sorted(set(seq.output_ids)), dtype=torch.long, device=logits.device)
        logits[out] -= p.presence_penalty
    return logits


def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p == 0.0:
        return logits
    threshold = logits.max() + math.log(min_p)
    return logits.masked_fill(logits < threshold, -math.inf)


def apply_top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """照 vLLM 的 apply_top_k_top_p_pytorch（單一列）。top_k <= 0 或 >= vocab 代表不限制。"""
    vocab = logits.shape[-1]
    use_k = 0 < top_k < vocab
    if not use_k and top_p >= 1.0:
        return logits
    sorted_logits, idx = logits.sort(descending=False)
    if use_k:
        kth = sorted_logits[vocab - top_k]
        sorted_logits = sorted_logits.masked_fill(sorted_logits < kth, -math.inf)
    if top_p < 1.0:
        cum = sorted_logits.softmax(-1).cumsum(-1)
        mask = cum <= 1 - top_p
        mask[-1] = False  # 至少留一個
        sorted_logits = sorted_logits.masked_fill(mask, -math.inf)
    return torch.empty_like(logits).scatter_(-1, idx, sorted_logits)


class Sampler:
    def __init__(self, seed: int | None = None, device: torch.device | str = "cpu"):
        self.generator = torch.Generator(device=device)
        if seed is not None:
            self.generator.manual_seed(seed)
        else:
            self.generator.seed()

    def __call__(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
        """logits [num_seqs, vocab]：每條 sequence 最後位置的 logits。"""
        if logits.shape[0] != len(seqs):
            raise ValueError(f"logits 有 {logits.shape[0]} 列，sequence 有 {len(seqs)} 條")
        return [self.sample_one(logits[i], s) for i, s in enumerate(seqs)]

    def sample_one(self, logits: torch.Tensor, seq: Sequence) -> int:
        p = seq.sampling
        x = logits.float().clone()
        if p.uses_penalties:
            x = apply_penalties(x, seq)
        if p.greedy:
            return int(x.argmax())
        x = x / p.temperature
        x = apply_min_p(x, p.min_p)
        x = apply_top_k_top_p(x, p.top_k, p.top_p)
        probs = x.softmax(-1)
        gen = seq.generator if seq.generator is not None else self.generator
        q = torch.empty_like(probs).exponential_(generator=gen)
        return int((probs / q).argmax())
