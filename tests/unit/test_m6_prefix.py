"""M6-C：用真正的 KV 頁面、可注入失敗的狀態複本，獨立測索引和生命週期。"""

from dataclasses import dataclass

import pytest
import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.prefix import PrefixStore
from engine.cache.spec import CacheSpec
from engine.core.sequence import Batch, Sequence


@dataclass(frozen=True)
class State:
    num_tokens: int
    tokens: tuple[int, ...]

    @property
    def nbytes(self):
        return 8 * self.num_tokens


class Cache(PagedCacheManager):
    fail = None

    def __init__(self, blocks=12):
        super().__init__(CacheSpec([0], 1, 1, torch.float32, []), blocks, 2, 3)

    def save_prefix_state(self, seq):
        if self.fail == "save":
            raise RuntimeError("save failed")
        return State(seq.num_computed, tuple(seq.prompt_ids[: seq.num_computed]))

    def load_prefix_state(self, seq, state):
        assert tuple(seq.prompt_ids[: state.num_tokens]) == state.tokens
        seq.num_computed = state.num_tokens
        if self.fail == "load":
            raise RuntimeError("load failed")


def allocate(cm, ids, scope="default"):
    seq = Sequence(ids, prefix_scope=scope)
    cm.allocate(seq, len(ids))
    return seq


def write(cm, seq, end):
    """將編號當作 K、相反數當作 V，連同先前所有命中位置一起比對。"""
    start = seq.num_computed
    batch = Batch.single(seq.prompt_ids[start:end], start, is_prefill=True)
    batch.seqs = [seq]
    view = cm.view(batch)
    x = batch.input_ids.float().reshape(-1, 1, 1)
    k, v = view.append_kv(0, 0, x, -x)
    assert k.flatten().tolist() == seq.prompt_ids[:end]
    assert torch.equal(k, -v)
    view.forward_done([end - start])
    seq.num_computed = end


def publish(cm, store, ids):
    seq = allocate(cm, ids)
    write(cm, seq, 4)
    assert store.publish(seq)
    cm.free(seq)


def probe(cm, store, ids, expected, scope="default"):
    seq = allocate(cm, ids, scope)
    assert store.restore(seq) == seq.num_computed == expected
    write(cm, seq, len(ids))
    cm.free(seq)


def test_longest_exact_prefix_excludes_tail_and_other_scopes():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    ids = list(range(9))
    seq = allocate(cm, ids)
    for n in (4, 8):
        write(cm, seq, n)
        assert store.publish(seq)
        assert not store.publish(seq)
    cm.free(seq)
    assert store.stats.saves == 2 and store.state_bytes == (4 + 8) * 8
    assert len(store) == 2 and cm.num_free_blocks == cm.num_blocks - 4
    probe(cm, store, ids, 8)
    probe(cm, store, ids[:8], 4)
    probe(cm, store, ids[:4], 0)
    probe(cm, store, ids[:7] + [99, 8], 4)
    probe(cm, store, [99] + ids[1:], 0)
    probe(cm, store, ids, 0, scope="other")
    assert store.stats.lookups == 6 and store.stats.hits == 3
    assert store.stats.queried_tokens == 48 and store.stats.reused_tokens == 16
    store.clear()
    assert store.state_bytes == 0
    cm.check_idle()


def test_private_tails_survive_clear_free_and_pool_exhaustion():
    cm = Cache(10)
    store = PrefixStore(cm, interval=4, max_entries=2)
    source, a, b = [allocate(cm, [1, 2, 3, 4, i, i]) for i in (5, 6, 7)]
    write(cm, source, 4)
    assert store.publish(source)
    for fork in (a, b):
        assert store.restore(fork) == 4
        assert fork.kv_blocks[:2] == source.kv_blocks[:2]
    assert len({s.state_slot for s in (source, a, b)}) == 3
    assert len({s.kv_blocks[2] for s in (source, a, b)}) == 3
    write(cm, source, 6)
    write(cm, a, 6)
    assert cm.num_free_blocks == 5
    store.clear()
    assert len(store) == 0 and cm.num_free_blocks == 5
    cm.free(source)
    cm.free(a)
    assert cm.num_free_blocks == 7
    noise = allocate(cm, [99] * 14)
    assert not set(noise.kv_blocks).intersection(b.kv_blocks)
    write(cm, noise, 14)
    write(cm, b, 6)
    cm.free(noise)
    cm.free(b)
    cm.check_idle()


def test_promote_fork_to_longer_checkpoint():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    ids = list(range(9))
    publish(cm, store, ids)
    branch = allocate(cm, ids[:4] + [9] * 5)
    assert store.restore(branch) == 4
    write(cm, branch, 8)
    assert store.publish(branch)
    cm.free(branch)
    probe(cm, store, ids, 4)
    probe(cm, store, branch.prompt_ids, 8)
    # 淘汰較短的前綴不能釋放較長 checkpoint 仍持有的前兩頁。
    store.make_room(cm.num_blocks - 2)
    assert cm.num_free_blocks >= cm.num_blocks - 2
    store.clear()
    cm.check_idle()


def test_lru_promotes_hits_and_make_room_stops_once_satisfied():
    cm = Cache(8)
    store = PrefixStore(cm, interval=4, max_entries=2)
    a, b, c = ([i] * 5 for i in range(3))
    publish(cm, store, a)
    publish(cm, store, b)
    probe(cm, store, a, 4)
    publish(cm, store, c)
    assert len(store) == 2
    probe(cm, store, b, 0)
    probe(cm, store, a, 4)
    probe(cm, store, c, 4)
    store.make_room(4)
    assert len(store) == 2
    store.make_room(5)
    assert len(store) == 1 and cm.num_free_blocks == 6
    probe(cm, store, a, 0)
    probe(cm, store, c, 4)
    store.make_room(8)
    assert len(store) == 0
    cm.check_idle()


def test_pressure_cannot_recycle_active_pages():
    cm = Cache(6)
    store = PrefixStore(cm, interval=4, max_entries=2)
    ids = [1] * 5
    publish(cm, store, ids)
    active = allocate(cm, ids)
    assert store.restore(active) == 4
    store.make_room(6)
    assert cm.num_free_blocks == 3
    noise = allocate(cm, [7] * 6)
    write(cm, noise, 6)
    write(cm, active, 5)
    cm.free(noise)
    cm.free(active)
    store.clear()
    cm.check_idle()


@pytest.mark.parametrize("failure", ["save", "load"])
def test_partial_failure_releases_every_reference(failure):
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    ids = list(range(5))
    publish(cm, store, ids)
    seq = allocate(cm, ids if failure == "load" else [99] * 5)
    cm.fail = failure
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        if failure == "save":
            write(cm, seq, 4)
            store.publish(seq)
        else:
            store.restore(seq)
    cm.free(seq)
    cm.fail = None
    probe(cm, store, ids, 4)
    probe(cm, store, [99] * 5, 0)
    store.clear()
    cm.check_idle()


def test_skip_partial_intervals_and_last_token():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    seq = allocate(cm, list(range(8)))
    for n in (2, 5, 8):
        write(cm, seq, n)
        assert not store.publish(seq)
    assert len(store) == 0
    cm.free(seq)
    cm.check_idle()


@pytest.mark.parametrize(("interval", "entries"), [(0, 2), (3, 2), (4, 0), (4, -1)])
def test_validate_capacity_and_alignment(interval, entries):
    with pytest.raises(ValueError):
        PrefixStore(Cache(), interval=interval, max_entries=entries)


def test_scope_requires_nonempty_name():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    assert Sequence([1]).prefix_scope == "default"
    seq = allocate(cm, [1] * 5)
    seq.prefix_scope = ""
    with pytest.raises(ValueError):
        store.restore(seq)
    cm.free(seq)
    cm.check_idle()


def test_restore_needs_full_allocation_and_fresh_cursor():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    seq = Sequence([1] * 5)
    with pytest.raises(ValueError):
        store.restore(seq)
    cm.allocate(seq, 4)
    with pytest.raises(ValueError):
        store.restore(seq)
    cm.allocate(seq, 5)
    write(cm, seq, 4)
    with pytest.raises(ValueError):
        store.restore(seq)
    cm.free(seq)
    cm.check_idle()


def test_mismatched_state_cursor_cannot_publish_or_attach(monkeypatch):
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=2)
    seq = allocate(cm, [1] * 5)
    write(cm, seq, 4)
    with monkeypatch.context() as patch:
        patch.setattr(cm, "save_prefix_state", lambda _: State(3, (1, 1, 1)))
        with pytest.raises(ValueError):
            store.publish(seq)
    assert len(store) == 0 and store.state_bytes == 0
    assert store.publish(seq)
    cm.free(seq)
    fresh = allocate(cm, [1] * 5)
    pages = list(fresh.kv_blocks)
    monkeypatch.setattr(cm, "load_prefix_state", lambda seq, state: None)
    with pytest.raises(ValueError):
        store.restore(fresh)
    assert fresh.kv_blocks == pages and store.stats.hits == 0
    cm.free(fresh)
    store.clear()
    cm.check_idle()


def test_repeated_reuse_eviction_and_cancellation():
    cm = Cache(7)
    store = PrefixStore(cm, interval=4, max_entries=2)
    for i in range(100):
        ids = [i // 2] * 4 + [i]
        seq = allocate(cm, ids)
        if i % 2:
            assert store.restore(seq) == 4
            if i % 4 == 1:
                write(cm, seq, 5)
            # Alternate normal completion with cancellation immediately after a hit.
        else:
            assert store.restore(seq) == 0
            write(cm, seq, 4)
            assert store.publish(seq)
        cm.free(seq)
        assert cm.num_free_blocks == 7 - 2 * len(store)
    assert store.stats.hits == 50 and store.stats.evictions == 48
    store.clear()
    cm.check_idle()


def test_publisher_and_borrower_cannot_rewind_after_index_eviction():
    cm = Cache()
    store = PrefixStore(cm, interval=4, max_entries=1)
    ids = list(range(7))
    a, b = (allocate(cm, ids) for _ in range(2))
    checkpoint = cm.snapshot_state(a)
    stale = cm.view(Batch.from_seqs([a], is_prefill=True))
    write(cm, a, 4)
    assert store.publish(a) and store.restore(b) == 4
    store.clear()
    with pytest.raises(RuntimeError, match="shared KV"):
        x = torch.zeros(7, 1, 1)
        stale.append_kv(0, 0, x, x)
    for s in (a, b):
        with pytest.raises(ValueError, match="shared KV"):
            cm.restore_state(s, checkpoint)
        write(cm, s, 7)
        cm.free(s)
        assert s.shared_until == 0
    cm.check_idle()

    # Reusing the same Sequence, slot and position must not revive an old view.
    a = allocate(cm, ids)
    stale = cm.view(Batch.from_seqs([a], is_prefill=True))
    write(cm, a, 4)
    assert store.publish(a)
    cm.free(a)
    a.num_computed = 0
    cm.allocate(a, len(ids))
    with pytest.raises(RuntimeError, match="stale"):
        stale.append_kv(0, 0, x, x)
    cm.free(a)
    probe(cm, store, ids, 4)
    store.clear()
    cm.check_idle()
