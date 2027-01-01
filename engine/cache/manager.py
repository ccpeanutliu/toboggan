"""CacheManager：paged KV pool 加 GDN state slot pool（計畫第 4、5 節）。

- KV：每個 attention 層一塊 `[num_blocks, block_size, kv_heads, head_dim]`。sequence 拿到的 block 依序
  串起來就是它的 KV，位置 p 在第 `p // block_size` 個 block 的第 `p % block_size` 格。
- GDN state：每個 GDN 層一塊 `[num_slots, ...]`。一條 sequence 從進 running 到結束固定佔一個 slot，
  slot 在配出去時清成 0。
- 只看 CacheSpec 的數字，不知道模型架構。

`snapshot_state` 與 `restore_state` 從 M2 就存在（計畫第 5 節）：prefix caching 與 MTP 回滾都靠它。
KV 不需要 snapshot：回到較早的位置後，之後的位置會被重新寫過。
"""

from __future__ import annotations

from dataclasses import dataclass
from weakref import ReferenceType, ref

import torch

from engine.cache.prefix import PrefixStore
from engine.cache.spec import CacheSpec
from engine.cache.view import CacheFullError, GdnState
from engine.core.sequence import Batch, Sequence


@dataclass
class StateHandle:
    """一條 sequence 在某個位置的 GDN state 複本。"""

    num_tokens: int  # snapshot 時已經寫進 cache 的位置數
    conv: dict[int, torch.Tensor]  # layer -> [conv_dim, kernel_size - 1]
    recurrent: dict[int, torch.Tensor]  # layer -> [num_v_heads, k_head_dim, v_head_dim]

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (*self.conv.values(), *self.recurrent.values()))


@dataclass
class GdnPrefixState(StateHandle):
    """A manager-bound pair of convolution and recurrent states at one position."""

    owner: ReferenceType[PagedCacheManager]


class PagedCacheManager:
    def __init__(
        self,
        spec: CacheSpec,
        num_blocks: int,
        block_size: int,
        num_slots: int,
        device: torch.device | str = "cpu",
    ):
        if num_blocks < 1 or block_size < 1 or num_slots < 1:
            raise ValueError("num_blocks、block_size、num_slots 都必須 >= 1")
        self.prefix: PrefixStore | None = None
        self.spec = spec
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_slots = num_slots
        self.device = torch.device(device)
        shape = (num_blocks, block_size, spec.kv_heads, spec.head_dim)
        self.k = {i: torch.zeros(shape, dtype=spec.kv_dtype, device=device) for i in spec.kv_layers}
        self.v = {i: torch.zeros(shape, dtype=spec.kv_dtype, device=device) for i in spec.kv_layers}
        self.conv = {
            s.layer: torch.zeros((num_slots, *s.conv), dtype=s.conv_dtype, device=device)
            for s in spec.state_shapes
        }
        self.recurrent = {
            s.layer: torch.zeros((num_slots, *s.recurrent), dtype=s.recurrent_dtype, device=device)
            for s in spec.state_shapes
        }
        # 反過來放，pop() 從小的編號開始配，方便除錯
        self._free_blocks = list(range(num_blocks - 1, -1, -1))
        self._free_slots = list(range(num_slots - 1, -1, -1))

    # ---- 空間 ----

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    def blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def blocks_needed(self, seq: Sequence, new_tokens: int) -> int:
        return max(0, self.blocks_for(seq.num_computed + new_tokens) - len(seq.kv_blocks))

    def can_admit(self, seq: Sequence, new_tokens: int) -> bool:
        """seq 再寫 new_tokens 個位置所需的 block（沒有 slot 時再加一個 slot）是否都有空。"""
        if seq.state_slot is None and not self._free_slots:
            return False
        return self.blocks_needed(seq, new_tokens) <= len(self._free_blocks)

    def allocate(self, seq: Sequence, new_tokens: int) -> None:
        if not self.can_admit(seq, new_tokens):
            raise CacheFullError(
                f"sequence {seq.seq_id} 需要 {self.blocks_needed(seq, new_tokens)} 個 block"
                f"{'與 1 個 state slot' if seq.state_slot is None else ''}，"
                f"剩 {len(self._free_blocks)} 個 block、{len(self._free_slots)} 個 slot"
            )
        if seq.state_slot is None:
            slot = self._free_slots.pop()
            for t in (*self.conv.values(), *self.recurrent.values()):
                t[slot].zero_()
            seq.state_slot = slot
        for _ in range(self.blocks_needed(seq, new_tokens)):
            seq.kv_blocks.append(self._free_blocks.pop())

    def free(self, seq: Sequence) -> None:
        """歸還 seq 的 block 與 slot。重複呼叫沒有作用。"""
        if self.prefix is None:
            self._free_blocks.extend(reversed(seq.kv_blocks))
        else:
            self.prefix.release(reversed(seq.kv_blocks))
        seq.kv_blocks = []
        seq.shared_until = 0
        if seq.state_slot is not None:
            self._free_slots.append(seq.state_slot)
            seq.state_slot = None

    def check_idle(self) -> None:
        """沒有任何 sequence 佔用時呼叫：確認兩個 pool 都回到初始狀態（沒有遺失也沒有重複）。"""
        problems = []
        if sorted(self._free_blocks) != list(range(self.num_blocks)):
            problems.append(
                f"free block 清單有 {len(self._free_blocks)} 個，應為 {self.num_blocks} 個不重複的 block"
            )
        if sorted(self._free_slots) != list(range(self.num_slots)):
            problems.append(
                f"free slot 清單有 {len(self._free_slots)} 個，應為 {self.num_slots} 個不重複的 slot"
            )
        if problems:
            raise AssertionError("；".join(problems))

    # ---- model 用的 view ----

    def view(self, batch: Batch) -> PagedCacheView:
        return PagedCacheView(self, batch)

    # ---- state 的 snapshot 與 restore ----

    def _gdn_prefix_slot(self, seq: Sequence, n: int) -> int:
        slot = self._slot(seq)
        if not 0 <= slot < self.num_slots or slot in self._free_slots:
            raise ValueError("unallocated GDN prefix slot")
        if type(n) is not int or not 0 < n <= min(
            seq.num_tokens, len(seq.kv_blocks) * self.block_size
        ):
            raise ValueError("invalid GDN prefix length or insufficient KV capacity")
        layers = {shape.layer for shape in self.spec.state_shapes}
        if not layers or layers != self.conv.keys() or layers != self.recurrent.keys():
            raise ValueError("incomplete GDN prefix layers")
        return slot

    @torch.no_grad()
    def save_prefix_state(self, seq: Sequence) -> GdnPrefixState:
        """Caller publishes only after forward and scheduler commit both succeed."""
        self._gdn_prefix_slot(seq, seq.num_computed)
        state = self.snapshot_state(seq)
        return GdnPrefixState(state.num_tokens, state.conv, state.recurrent, ref(self))

    @torch.no_grad()
    def load_prefix_state(self, seq: Sequence, state: GdnPrefixState) -> None:
        """Copy into a fresh slot. PrefixStore attaches the matching global pages."""
        if not isinstance(state, GdnPrefixState) or state.owner() is not self:
            raise ValueError("foreign GDN prefix state")
        if seq.num_computed:
            raise ValueError("expected a fresh GDN prefix slot")
        slot = self._gdn_prefix_slot(seq, state.num_tokens)
        # Validate both halves before the first copy. copy_ silently broadcasts
        # mismatched shapes and converts dtypes, including recurrent FP32.
        pairs = ((self.conv, state.conv), (self.recurrent, state.recurrent))
        for pool, saved in pairs:
            if pool.keys() != saved.keys():
                raise ValueError("invalid GDN prefix layers")
            for layer, t in pool.items():
                src = saved[layer]
                if (
                    not isinstance(src, torch.Tensor)
                    or src.shape != t.shape[1:]
                    or src.dtype != t.dtype
                    or src.device != t.device
                    or src.layout != t.layout
                ):
                    raise ValueError("invalid GDN prefix tensor")
        for pool, saved in pairs:
            for layer, t in pool.items():
                t[slot].copy_(saved[layer])
        seq.num_computed = state.num_tokens

    def snapshot_state(
        self, seq: Sequence, device: torch.device | str | None = None
    ) -> StateHandle:
        """複製 seq 目前的 GDN state。device 可以指定到 host（例如 "cpu"）以節省 GPU 記憶體。"""
        slot = self._slot(seq)
        dev = self.device if device is None else torch.device(device)
        return StateHandle(
            num_tokens=seq.num_computed,
            conv={k: t[slot].to(dev, copy=True) for k, t in self.conv.items()},
            recurrent={k: t[slot].to(dev, copy=True) for k, t in self.recurrent.items()},
        )

    def restore_state(self, seq: Sequence, h: StateHandle) -> None:
        """把 h 的 state 寫回 seq 的 slot，並把 seq.num_computed 設回 h 的位置。

        前提：seq 的 KV 在位置 0 .. h.num_tokens-1 已經是對的（同一條 sequence 回到較早的位置，或 M5 的
        prefix cache 已經把共用的 block 接上）。所以要求 h.num_tokens <= seq.num_computed。
        已寫進 KV 的位置不動：之後的 forward 會從 h.num_tokens 起重新寫。

        呼叫的人要負責 token：restore 之後 seq.token_ids[h.num_tokens:] 就是下一次 forward 要送的 token。
        要交回 Scheduler 做 decode 時，必須剛好剩 1 個（MTP 回滾：拿掉被拒絕的 draft token，留下修正的那個）。
        """
        slot = self._slot(seq)
        if h.num_tokens < seq.shared_until:
            raise ValueError("cannot rewind into shared KV")
        if h.num_tokens > seq.num_computed:
            raise ValueError(
                f"snapshot 在位置 {h.num_tokens}，但 sequence 的 KV 只算到 {seq.num_computed}；"
                "只能回到已經算過的位置"
            )
        if set(h.conv) != set(self.conv) or set(h.recurrent) != set(self.recurrent):
            raise ValueError("snapshot 的層和這個 cache 不同")
        for k, t in self.conv.items():
            t[slot].copy_(h.conv[k])
        for k, t in self.recurrent.items():
            t[slot].copy_(h.recurrent[k])
        seq.num_computed = h.num_tokens

    def _slot(self, seq: Sequence) -> int:
        if seq.state_slot is None:
            raise ValueError(f"sequence {seq.seq_id} 沒有 state slot")
        return seq.state_slot


class PagedCacheView:
    """一次 forward 用的 view：batch 裡每條 sequence 的 block 與 slot。只能用一次。"""

    def __init__(self, cm: PagedCacheManager, batch: Batch):
        if not batch.seqs or len(batch.seqs) != batch.num_seqs:
            raise ValueError("PagedCacheView 需要 Scheduler 組的 batch（帶 seqs）")
        self.cm = cm
        self.broken = False
        self._used = False
        self._seqs = tuple(batch.seqs)
        self._allocations = tuple(s.kv_blocks for s in batch.seqs)
        self.starts = [s.num_computed for s in batch.seqs]
        self._slots = []
        self._blocks = []
        bs = cm.block_size
        for s in batch.seqs:
            self._slots.append(cm._slot(s))
            self._blocks.append(torch.tensor(s.kv_blocks, dtype=torch.long, device=cm.device))
        cu = batch.cu_seqlens.tolist()
        # 每條 sequence 0 .. end-1 位置在攤平後的 pool（[num_blocks * block_size, ...]）裡的編號
        self._index = []
        for i, blocks in enumerate(self._blocks):
            end = self.starts[i] + cu[i + 1] - cu[i]
            if end > len(blocks) * bs:
                raise CacheFullError(
                    f"sequence {batch.seqs[i].seq_id} 要寫到第 {end} 個位置，只配了 {len(blocks)} 個 block"
                )
            pos = torch.arange(end, device=cm.device)
            self._index.append(blocks[pos // bs] * bs + pos % bs)

    def _check_owner(self, i: int) -> None:
        seq = self._seqs[i]
        if self.cm.prefix is not None and (
            self._allocations[i] is not seq.kv_blocks
            or self.starts[i] < seq.shared_until
            or seq.state_slot != self._slots[i]
            or seq.num_computed != self.starts[i]
        ):
            raise RuntimeError("stale view or attempted write into shared KV")

    def capacity(self, i: int) -> int:
        return len(self._blocks[i]) * self.cm.block_size

    def append_kv(
        self, layer: int, i: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._used:
            raise RuntimeError("這個 view 已經用過了；每次 forward 要重新呼叫 CacheManager.view")
        start, idx = self.starts[i], self._index[i]
        self._check_owner(i)
        end = start + k.shape[0]
        if end != idx.numel():
            raise ValueError(
                f"sequence {i} 這次應該寫 {idx.numel() - start} 個位置，收到 {k.shape[0]} 個"
            )
        kp = self.cm.k[layer].view(-1, *self.cm.k[layer].shape[2:])
        vp = self.cm.v[layer].view(-1, *self.cm.v[layer].shape[2:])
        kp[idx[start:]] = k
        vp[idx[start:]] = v
        return kp[idx], vp[idx]

    def gdn_state(self, layer: int, i: int) -> GdnState:
        if self._used:
            raise RuntimeError("這個 view 已經用過了；每次 forward 要重新呼叫 CacheManager.view")
        self._check_owner(i)
        slot = self._slots[i]
        return GdnState(conv=self.cm.conv[layer][slot], recurrent=self.cm.recurrent[layer][slot])

    def forward_done(self, num_new: list[int]) -> None:
        # num_computed 由 Scheduler.commit 更新（它也要決定 sequence 是否結束）；這裡只防止 view 被重用
        self._used = True
