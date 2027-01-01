"""Muse sliding KV rings plus global KV pages, with absolute sequence cursors.

Reference: transformers 5.27.0 cache_utils.py DynamicSlidingWindowLayer.update
and modeling_muse_glimmer.py. Unlike HF's concatenated sliding buffer, reuse
a fixed ring per slot. The contiguous SequenceCache remains the full oracle.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from engine.cache.manager import PagedCacheManager, PagedCacheView, StateHandle
from engine.cache.spec import CacheSpec
from engine.core.sequence import Batch, Sequence


@dataclass(frozen=True, kw_only=True)
class MuseCacheSpec(CacheSpec):
    sliding_layers: tuple[int, ...]
    window: int

    def __post_init__(self):
        if (
            type(self.window) is not int
            or self.window < 1
            or self.kv_heads < 1
            or self.head_dim < 1
            or self.kv_dtype not in (torch.float32, torch.bfloat16)
            or self.state_shapes
            or self.host_tables
            or self.aux_bytes_per_block
            or len(set(self.kv_layers)) != len(self.kv_layers)
            or len(set(self.sliding_layers)) != len(self.sliding_layers)
            or not self.sliding_layers
            or not set(self.sliding_layers) < set(self.kv_layers)
        ):
            raise ValueError("expected mixed global and sliding Muse KV layers")

    @property
    def global_layers(self) -> tuple[int, ...]:
        return tuple(i for i in self.kv_layers if i not in self.sliding_layers)

    @property
    def kv_bytes_per_token(self) -> int:
        """Only global layers grow with the number of pages."""
        return len(self.global_layers) * 2 * self.kv_heads * self.head_dim * self.kv_dtype.itemsize

    @property
    def state_bytes_per_seq(self) -> int:
        """Per-slot memory is local KV, with no GDN buffers."""
        return (
            len(self.sliding_layers)
            * self.window
            * 2
            * self.kv_heads
            * self.head_dim
            * self.kv_dtype.itemsize
        )

    def capacity_bytes(self, num_blocks: int, block_size: int, num_slots: int) -> int:
        if any(type(n) is not int or n < 1 for n in (num_blocks, block_size, num_slots)):
            raise ValueError("expected positive integer blocks, block size and slots")
        return (
            self.kv_bytes_per_token * num_blocks * block_size + self.state_bytes_per_seq * num_slots
        )


def muse_cache_spec(cfg, dtype: torch.dtype) -> MuseCacheSpec:
    kinds = cfg.layer_types
    if len(kinds) != cfg.num_hidden_layers or not set(kinds) <= {
        "full_attention",
        "sliding_attention",
    }:
        raise ValueError("invalid Muse layer types")
    return MuseCacheSpec(
        kv_layers=list(range(len(kinds))),
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        kv_dtype=dtype,
        state_shapes=[],
        sliding_layers=tuple(i for i, kind in enumerate(kinds) if kind == "sliding_attention"),
        window=cfg.sliding_window,
    )


class MuseCacheManager(PagedCacheManager):
    def __init__(
        self,
        spec: MuseCacheSpec,
        num_blocks: int,
        block_size: int,
        num_slots: int,
        device: torch.device | str = "cpu",
    ):
        pages = CacheSpec(list(spec.global_layers), spec.kv_heads, spec.head_dim, spec.kv_dtype, [])
        super().__init__(pages, num_blocks, block_size, num_slots, device)
        self.spec = spec
        shape = (num_slots, spec.window, spec.kv_heads, spec.head_dim)
        self.local_k = {
            i: torch.zeros(shape, dtype=spec.kv_dtype, device=device) for i in spec.sliding_layers
        }
        self.local_v = {i: torch.zeros_like(k) for i, k in self.local_k.items()}
        # Per-slot layer cursors are replaced on free, invalidating outstanding views.
        self._ends: list[dict[int, int]] = [{} for _ in range(num_slots)]

    def free(self, seq: Sequence) -> None:
        if seq.state_slot is not None:
            self._ends[seq.state_slot] = {}
        super().free(seq)

    def view(self, batch: Batch) -> "MuseCacheView":
        return MuseCacheView(self, batch)

    def snapshot_state(self, seq: Sequence, device=None) -> StateHandle:
        raise NotImplementedError("Muse rolling KV requires replay after preemption")

    def restore_state(self, seq: Sequence, h: StateHandle) -> None:
        raise NotImplementedError("Muse rolling KV cannot be rewound with a GDN snapshot")


class MuseCacheView(PagedCacheView):
    cm: MuseCacheManager

    def __init__(self, cm: MuseCacheManager, batch: Batch):
        super().__init__(cm, batch)
        if len(set(self._slots)) != len(self._slots):
            raise ValueError("duplicate Muse cache slot")
        self._writes = 0
        self._ends = [cm._ends[slot] for slot in self._slots]
        self._counts = [
            idx.numel() - start for idx, start in zip(self._index, self.starts, strict=True)
        ]

    def append_kv(self, layer: int, i: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        cm = self.cm
        spec = cm.spec
        if not 0 <= i < len(self._slots) or layer not in spec.kv_layers:
            raise ValueError("invalid Muse sequence or layer")
        slot, start, count = self._slots[i], self.starts[i], self._counts[i]
        ends = self._ends[i]
        if self._used or self.broken or ends is not cm._ends[slot] or ends.get(layer, 0) != start:
            raise RuntimeError("stale or non-contiguous Muse KV write")
        shape = (count, spec.kv_heads, spec.head_dim)
        device = next(iter(cm.k.values())).device
        if count < 1 or any(
            t.shape != shape or t.dtype != spec.kv_dtype or t.device != device for t in (k, v)
        ):
            raise ValueError("unexpected Muse KV length, shape, dtype or device")

        if layer in cm.k:
            result = super().append_kv(layer, i, k, v)
        else:
            # Return the entire pending chunk, including positions that later
            # queries in this very chunk will evict. Gather before overwriting.
            window = spec.window
            prior = torch.arange(max(0, start - window + 1), start, device=device) % window
            ring_k, ring_v = cm.local_k[layer][slot], cm.local_v[layer][slot]
            result = torch.cat((ring_k[prior], k)), torch.cat((ring_v[prior], v))
            # A chunk longer than the ring writes only its tail, with no duplicate
            # destination indices (also deterministic on CUDA).
            end = start + count
            dest = torch.arange(max(start, end - window), end, device=device) % window
            ring_k[dest] = k[-window:]
            ring_v[dest] = v[-window:]
        ends[layer] = start + count
        self._writes += 1
        return result

    def forward_done(self, num_new: list[int]) -> None:
        if self._used or self.broken:
            raise RuntimeError("invalid Muse cache view")
        if num_new != self._counts:
            raise ValueError("Muse KV lengths differ from batch")
        if self._writes != len(self._slots) * len(self.cm.spec.kv_layers) or any(
            ends is not self.cm._ends[slot]
            for ends, slot in zip(self._ends, self._slots, strict=True)
        ):
            raise RuntimeError("incomplete or stale Muse cache view")
        super().forward_done(num_new)
