"""單一 sequence 的連續 cache：KV 用預先配置的連續 buffer，GDN state 每層一份。

M1 的工具（greedy、layerdiff）和測試用它；engine loop 用 `engine.cache.manager` 的 paged pool。
兩者實作同一個 CacheView 介面，測試裡互相對照。
"""

from __future__ import annotations

import torch

from engine.cache.spec import CacheSpec
from engine.cache.view import CacheFullError, GdnState

__all__ = ["CacheFullError", "GdnState", "SequenceCache"]


class SequenceCache:
    def __init__(self, spec: CacheSpec, max_tokens: int, device: torch.device | str = "cpu"):
        self.spec = spec
        self.max_tokens = max_tokens
        shape = (max_tokens, spec.kv_heads, spec.head_dim)
        self._k = {
            i: torch.zeros(shape, dtype=spec.kv_dtype, device=device) for i in spec.kv_layers
        }
        self._v = {
            i: torch.zeros(shape, dtype=spec.kv_dtype, device=device) for i in spec.kv_layers
        }
        self._state = {
            s.layer: GdnState(
                conv=torch.zeros(s.conv, dtype=s.conv_dtype, device=device),
                recurrent=torch.zeros(s.recurrent, dtype=s.recurrent_dtype, device=device),
            )
            for s in spec.state_shapes
        }
        self.num_tokens = 0  # 已經寫進 cache 的位置數
        # forward 中途失敗時設成 True：GDN state 可能只更新了一部分，這個 cache 不能再用
        self.broken = False

    @classmethod
    def for_model(cls, model, max_tokens: int) -> SequenceCache:
        """依 model 的 cache_spec，在 model 所在的 device 上配一個能放 max_tokens 個位置的 cache。"""
        return cls(model.cache_spec, max_tokens, model.device)

    @property
    def starts(self) -> list[int]:
        return [self.num_tokens]

    def capacity(self, i: int) -> int:
        self._check(i)
        return self.max_tokens

    def append_kv(
        self, layer: int, i: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check(i)
        start = self.num_tokens
        end = start + k.shape[0]
        if end > self.max_tokens:
            raise CacheFullError(f"cache 只能放 {self.max_tokens} 個位置，要寫到第 {end} 個")
        self._k[layer][start:end] = k
        self._v[layer][start:end] = v
        return self._k[layer][:end], self._v[layer][:end]

    def gdn_state(self, layer: int, i: int) -> GdnState:
        self._check(i)
        return self._state[layer]

    def forward_done(self, num_new: list[int]) -> None:
        """forward 成功後由 model 呼叫，記下新寫入的位置數。"""
        self.num_tokens += num_new[0]

    @staticmethod
    def _check(i: int) -> None:
        if i != 0:
            raise ValueError("SequenceCache 只有一條 sequence")
