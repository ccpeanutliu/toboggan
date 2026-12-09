"""Batch：一次 forward 的輸入（計畫第 5 節）。

M1 只處理單一 sequence。欄位已經照計畫的形狀（攤平的 input_ids 加 cu_seqlens），M2 接上 scheduler
時不用改 model file 的介面。Sequence 與 SamplingParams 在 M2 加入。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    input_ids: torch.Tensor  # [total_tokens]，所有 sequence 攤平
    positions: torch.Tensor  # [total_tokens]
    cu_seqlens: torch.Tensor  # [num_seqs + 1]，每條 sequence 在攤平後的邊界
    is_prefill: bool

    @property
    def num_seqs(self) -> int:
        return self.cu_seqlens.numel() - 1

    @classmethod
    def single(cls, token_ids, start: int, is_prefill: bool, device=None) -> Batch:
        """單一 sequence：token_ids 是位置 start 開始的 token。"""
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).reshape(-1)
        n = ids.numel()
        if n == 0:
            raise ValueError("Batch 至少要有一個 token")
        return cls(
            input_ids=ids,
            positions=torch.arange(start, start + n, dtype=torch.long, device=ids.device),
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=ids.device),
            is_prefill=is_prefill,
        )
