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
