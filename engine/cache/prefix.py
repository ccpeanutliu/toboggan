"""Engine-local prefix checkpoints. Single writer, like Scheduler.

References: vLLM v1 design/prefix_caching (full immutable blocks, LRU),
SGLang RadixCache (ancestor identity). Keys here use exact tuple equality
over the entire path, scoped by a trusted caller, with no persisted hashes.
Only checkpoint boundaries are indexed. The continuation owns fresh pages.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

import torch

from engine.core.sequence import Sequence

if TYPE_CHECKING:
    from engine.cache.manager import PagedCacheManager


class Snapshot(Protocol):
    @property
    def num_tokens(self) -> int: ...

    @property
    def nbytes(self) -> int: ...


@dataclass(frozen=True)
class _Entry:
    blocks: tuple[int, ...]
    state: Snapshot


@dataclass
class PrefixStats:
    lookups: int = 0
    hits: int = 0
    queried_tokens: int = 0
    reused_tokens: int = 0
    saves: int = 0
    evictions: int = 0
    save_seconds: float = 0
    restore_seconds: float = 0


class PrefixStore:
    """The index and each active sequence hold one reference per page.

    Only *extra* references are recorded. Eviction drops the index's hold,
    never the live sequence's. No partial page is shared, so appending at a
    checkpoint always writes private storage.
    """

    def __init__(self, cm: PagedCacheManager, *, interval: int, max_entries: int):
        if type(interval) is not int or interval <= 0 or interval % cm.block_size:
            raise ValueError("interval must be a positive multiple of block size")
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if cm.prefix is not None:
            raise ValueError("cache manager already owns a prefix store")
        self.cm = cm
        self.interval = interval
        self.max_entries = max_entries
        self.stats = PrefixStats()
        self._entries: OrderedDict[tuple[str, tuple[int, ...]], _Entry] = OrderedDict()
        self._extra: Counter[int] = Counter()
        self.state_bytes = 0
        cm.prefix = self

    def __len__(self) -> int:
        return len(self._entries)

    def release(self, blocks) -> None:
        for block in blocks:
            if block not in self._extra:
                self.cm._free_blocks.append(block)
            elif self._extra[block] == 1:
                del self._extra[block]
            else:
                self._extra[block] -= 1

    def _evict(self) -> None:
        _, entry = self._entries.popitem(last=False)
        self.release(entry.blocks)
        self.state_bytes -= entry.state.nbytes
        self.stats.evictions += 1

    def make_room(self, count: int) -> None:
        while self._entries and self.cm.num_free_blocks < count:
            self._evict()

    def clear(self) -> None:
        while self._entries:
            self._evict()

    @staticmethod
    def _key(seq: Sequence, end: int):
        if not isinstance(seq.prefix_scope, str) or not seq.prefix_scope:
            raise ValueError("expected a nonempty prefix scope")
        return seq.prefix_scope, tuple(seq.prompt_ids[:end])

    def publish(self, seq: Sequence) -> bool:
        n = seq.num_computed
        if n <= 0 or n % self.interval or n >= len(seq.prompt_ids):
            return False
        key = self._key(seq, n)
        count = n // self.cm.block_size
        if seq.state_slot is None or len(seq.kv_blocks) < count:
            raise ValueError("prefix requires allocated KV and state")
        if key in self._entries:
            self._entries.move_to_end(key)
            return False
        if len(self) >= self.max_entries:
            self._evict()
        start = perf_counter()
        state = self.cm.save_prefix_state(seq)
        if state.num_tokens != n:
            raise ValueError("prefix state and KV cursor disagree")
        blocks = tuple(seq.kv_blocks[:count])
        self._entries[key] = _Entry(blocks, state)
        self._extra.update(blocks)
        seq.shared_until = n
        self.state_bytes += state.nbytes
        self.stats.saves += 1
        self.stats.save_seconds += perf_counter() - start
        return True

    def restore(self, seq: Sequence) -> int:
        if (
            seq.num_computed
            or seq.state_slot is None
            or len(seq.kv_blocks) < self.cm.blocks_for(len(seq.prompt_ids))
        ):
            raise ValueError("restore requires a fresh, fully allocated request")
        scope, _ = self._key(seq, 0)
        self.stats.lookups += 1
        self.stats.queried_tokens += len(seq.prompt_ids)
        # Bound work by retained checkpoints even for very long cold prompts.
        lengths = {len(ids) for owner, ids in self._entries if owner == scope}
        for end in sorted(lengths, reverse=True):
            if end < len(seq.prompt_ids):
                key = self._key(seq, end)
                if key in self._entries:
                    break
        else:
            return 0
        start = perf_counter()
        entry = self._entries[key]
        self.cm.load_prefix_state(seq, entry.state)
        if seq.num_computed != end:
            raise ValueError("invalid restored cursor")
        count = len(entry.blocks)
        self._extra.update(entry.blocks)
        self.release(seq.kv_blocks[:count])
        seq.kv_blocks[:count] = entry.blocks
        seq.shared_until = end
        self._entries.move_to_end(key)
        self.stats.hits += 1
        self.stats.reused_tokens += end
        self.stats.restore_seconds += perf_counter() - start
        return end


@dataclass(frozen=True)
class _PromptState:
    model_state: Snapshot
    tail: tuple[torch.Tensor, ...]
    hidden: torch.Tensor

    @property
    def num_tokens(self) -> int:
        return self.model_state.num_tokens

    @property
    def nbytes(self) -> int:
        return self.model_state.nbytes + self.hidden.nbytes + sum(t.nbytes for t in self.tail)


class ExactPromptStore(PrefixStore):
    """Reuse only an entire, identically scoped prefill. No change to its geometry.

    The saved final hidden row supplies the original logits input. Only full
    global KV pages are shared. Partial pages remain private for continuation.
    """

    def publish(self, seq: Sequence) -> bool:
        # Never let a partial checkpoint enter this index.
        return False

    def _tail(self, seq: Sequence, n: int) -> tuple[torch.Tensor, ...]:
        count, remainder = divmod(n, self.cm.block_size)
        if not remainder:
            return ()
        block = seq.kv_blocks[count]
        return tuple(pool[block, :remainder] for pool in (*self.cm.k.values(), *self.cm.v.values()))

    @torch.no_grad()
    def publish_prompt(self, seq: Sequence, hidden: torch.Tensor) -> bool:
        n = len(seq.prompt_ids)
        if n <= self.interval or seq.num_computed != n:
            return False
        key = self._key(seq, n)
        if seq.state_slot is None or len(seq.kv_blocks) < self.cm.blocks_for(n):
            raise ValueError("prompt requires allocated KV and state")
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 2
            or hidden.shape[0] != 1
            or not hidden.shape[1]
        ):
            raise ValueError("expected one final hidden row")
        if key in self._entries:
            self._entries.move_to_end(key)
            return False
        if len(self) >= self.max_entries:
            self._evict()
        start = perf_counter()
        model_state = self.cm.save_prefix_state(seq)
        if model_state.num_tokens != n:
            raise ValueError("prompt state and KV cursor disagree")
        snapshot = _PromptState(
            model_state, tuple(t.clone() for t in self._tail(seq, n)), hidden.clone()
        )
        blocks = tuple(seq.kv_blocks[: n // self.cm.block_size])
        self._entries[key] = _Entry(blocks, snapshot)
        self._extra.update(blocks)
        seq.shared_until = len(blocks) * self.cm.block_size
        self.state_bytes += snapshot.nbytes
        self.stats.saves += 1
        self.stats.save_seconds += perf_counter() - start
        return True

    @torch.no_grad()
    def restore_prompt(self, seq: Sequence) -> torch.Tensor | None:
        n = len(seq.prompt_ids)
        if (
            seq.num_computed
            or seq.shared_until
            or seq.state_slot is None
            or len(seq.kv_blocks) < self.cm.blocks_for(n)
        ):
            raise ValueError("restore requires a fresh, fully allocated request")
        key = self._key(seq, n)
        self.stats.lookups += 1
        self.stats.queried_tokens += n
        entry = self._entries.get(key)
        if entry is None:
            return None
        start = perf_counter()
        state = entry.state
        if not isinstance(state, _PromptState) or state.num_tokens != n:
            raise ValueError("invalid prompt snapshot")
        hidden = state.hidden.clone()
        self.cm.load_prefix_state(seq, state.model_state)
        if seq.num_computed != n:
            raise ValueError("invalid restored cursor")
        for dst, src in zip(self._tail(seq, n), state.tail, strict=True):
            dst.copy_(src)
        count = len(entry.blocks)
        self._extra.update(entry.blocks)
        self.release(seq.kv_blocks[:count])
        seq.kv_blocks[:count] = entry.blocks
        seq.shared_until = count * self.cm.block_size
        self._entries.move_to_end(key)
        self.stats.hits += 1
        self.stats.reused_tokens += n
        self.stats.restore_seconds += perf_counter() - start
        return hidden

    def restore(self, seq: Sequence) -> int:
        return 0 if self.restore_prompt(seq) is None else seq.num_computed
