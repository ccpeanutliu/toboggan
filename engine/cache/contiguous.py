"""M1 用的單一 sequence cache：KV 用預先配置的連續 buffer，GDN state 每層一份。

M2 會換成 paged KV pool 加 state slot pool（CacheManager）。這裡刻意只做 model file 需要的兩個動作，
讓之後替換時 model file 不用改：
  - `append_kv(layer, start, k, v)`：寫入位置 start 起的 k、v，回傳位置 0 到最後一個寫入位置的全部 k、v
  - `gdn_state(layer)`：拿到這一層的 conv state 與 recurrent state，由 model 就地更新
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.cache.spec import CacheSpec


@dataclass
class GdnState:
    conv: torch.Tensor  # [conv_dim, kernel_size - 1]
    recurrent: torch.Tensor  # [num_v_heads, k_head_dim, v_head_dim]，fp32


class CacheFullError(RuntimeError):
    pass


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

    def append_kv(
        self, layer: int, start: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = start + k.shape[0]
        if end > self.max_tokens:
            raise CacheFullError(f"cache 只能放 {self.max_tokens} 個位置，要寫到第 {end} 個")
        if start > self.num_tokens:
            raise ValueError(f"位置 {start} 之前還有沒寫入的位置（目前 {self.num_tokens} 個）")
        self._k[layer][start:end] = k
        self._v[layer][start:end] = v
        return self._k[layer][:end], self._v[layer][:end]

    def gdn_state(self, layer: int) -> GdnState:
        return self._state[layer]

    def advance(self, end: int) -> None:
        """一次 forward 結束後由 model 呼叫：位置 0 .. end-1 都已經寫入。"""
        self.num_tokens = max(self.num_tokens, end)
