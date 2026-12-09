"""每個模型宣告自己需要的 cache（計畫第 5 節）。Scheduler 與 CacheManager 只看這裡的數字，不看模型架構。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class StateShape:
    """一個 GDN 層的 state。"""

    layer: int
    conv: tuple[int, ...]
    conv_dtype: torch.dtype
    recurrent: tuple[int, ...]
    recurrent_dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        def size(shape: tuple[int, ...], dtype: torch.dtype) -> int:
            n = 1
            for d in shape:
                n *= d
            return n * dtype.itemsize

        return size(self.conv, self.conv_dtype) + size(self.recurrent, self.recurrent_dtype)


@dataclass(frozen=True)
class CacheSpec:
    kv_layers: list[int]  # 哪些層有 KV cache
    kv_heads: int
    head_dim: int
    kv_dtype: torch.dtype
    state_shapes: list[StateShape]  # 每個 GDN 層的 conv state 與 recurrent state
    aux_bytes_per_block: int = 0  # 例：QSA indexer key（M5）
    host_tables: dict[str, int] = field(default_factory=dict)  # 例：{"ngram": bytes}（M5）

    @property
    def kv_bytes_per_token(self) -> int:
        return len(self.kv_layers) * 2 * self.kv_heads * self.head_dim * self.kv_dtype.itemsize

    @property
    def state_bytes_per_seq(self) -> int:
        return sum(s.nbytes for s in self.state_shapes)
