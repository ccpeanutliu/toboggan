"""Model file 看到的 cache 介面（計畫第 5 節的 CacheView）。

Model 只透過這三個動作碰 cache，不知道背後是連續 buffer（M1 的 SequenceCache）還是 paged pool
（M2 的 CacheManager）：
  - `starts[i]`、`capacity(i)`：batch 裡第 i 條 sequence 已經寫進 cache 的位置數，以及最多能放幾個位置
  - `append_kv(layer, i, k, v)`：把第 i 條 sequence 這次的 k、v 寫在 `starts[i]` 之後，全域層回傳位置 0 起的全部 k、v。
    Muse 分頁快取的局部層只回傳本段需要的先前位置（最多視窗長度減一）與整段新資料
  - `gdn_state(layer, i)`：第 i 條 sequence 在這一層的 conv state 與 recurrent state，model 就地更新
forward 成功後 model 呼叫 `forward_done(每條 sequence 新寫入的位置數)`；中途失敗時 model 把 `broken` 設成 True。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class GdnState:
    conv: torch.Tensor  # [conv_dim, kernel_size - 1]
    recurrent: torch.Tensor  # [num_v_heads, k_head_dim, v_head_dim]，fp32


class CacheFullError(RuntimeError):
    pass


class CacheView(Protocol):
    starts: list[int]
    broken: bool

    def capacity(self, i: int) -> int: ...

    def append_kv(
        self, layer: int, i: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def gdn_state(self, layer: int, i: int) -> GdnState: ...

    def forward_done(self, num_new: list[int]) -> None: ...
