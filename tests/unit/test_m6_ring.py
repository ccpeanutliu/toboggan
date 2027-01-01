"""M6-D1. Private sliding snapshots with pre-attached global KV pages."""

from dataclasses import replace

import pytest
import torch

from engine.cache.muse import MuseCacheManager
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ring")
    build_tiny_muse().save_pretrained(path)
    return path


def _run(model, cm, seq):
    batch = Batch.from_seqs([seq], is_prefill=seq.num_uncomputed > 1)
    hidden = model.forward(batch, cm.view(batch), all_positions=True)
    seq.num_computed = seq.num_tokens
    return model.logits(hidden, all_positions=True)


@pytest.mark.parametrize("n", [2047, 2048, 2049, 4101])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_private_forks_and_rewind_match_uninterrupted_tiny(checkpoint, n, dtype):
    model = MuseForCausalLM(load_muse(checkpoint, dtype))
    cm = MuseCacheManager(model.cache_spec, 132, 64, 2)
    ids = torch.randint(4, 254, (n,), generator=torch.Generator().manual_seed(n)).tolist()
    source, fork = Sequence(ids), Sequence(ids)
    for seq in (source, fork):
        cm.allocate(seq, n + 4)
    _run(model, cm, source)
    state = cm.save_prefix_state(source)
    assert state.num_tokens == n
    assert state.nbytes == min(n, 2048) * 3 * 2 * 2 * 8 * dtype.itemsize
    assert state.rows.untyped_storage().nbytes() == state.nbytes
    frozen = state.rows.clone()
    # Stand in for the block index. Use independent pages, including the partial tail.
    for pool in (*cm.k.values(), *cm.v.values()):
        pool[fork.kv_blocks] = pool[source.kv_blocks]

    source.output_ids = [23, 37]
    reference = _run(model, cm, source)
    cm.load_prefix_state(fork, state)
    assert fork.num_computed == n
    fork.output_ids = [114]
    different = _run(model, cm, fork)
    assert not torch.equal(different[0], reference[0])
    source.output_ids.append(31)
    next_token = _run(model, cm, source)

    cm.load_prefix_state(fork, state)
    fork.output_ids = [23, 37]
    assert torch.equal(_run(model, cm, fork), reference)
    fork.output_ids.append(31)
    assert torch.equal(_run(model, cm, fork), next_token)
    # Roll back the source too. Independent writes must not affect either branch.
    cm.load_prefix_state(source, state)
    source.output_ids = [114]
    assert torch.equal(_run(model, cm, source), different)
    assert torch.equal(state.rows, frozen)
    cm.free(source)
    cm.free(fork)
    cm.check_idle()


def test_reused_slot_keeps_only_valid_rows_and_rejects_stale_view(checkpoint):
    model = MuseForCausalLM(load_muse(checkpoint))
    cm = MuseCacheManager(model.cache_spec, 2, 8, 1)
    seq = Sequence([55, 47])
    cm.allocate(seq, 3)
    for pool in (*cm.local_k.values(), *cm.local_v.values()):
        pool.fill_(float("nan"))
    _run(model, cm, seq)
    saved = cm.save_prefix_state(seq)
    assert saved.rows.shape == (6, 2, 2, 8) and saved.rows.isfinite().all()
    assert saved.nbytes == 768
    seq.output_ids = [48]
    old = cm.view(Batch.from_seqs([seq], is_prefill=False))
    cm.load_prefix_state(seq, saved)
    for layer in (0, 3):
        t = torch.zeros(1, 2, 8)
        with pytest.raises(RuntimeError, match="stale"):
            old.append_kv(layer, 0, t, t)
    expected = _run(model, cm, seq)
    cm.free(seq)
    # Reallocate the same pages and private slot. The global prefix is still intact.
    other = Sequence([55, 47, 48])
    cm.allocate(other, 3)
    cm.load_prefix_state(other, saved)
    assert torch.equal(_run(model, cm, other), expected)
    cm.free(other)
    cm.check_idle()


def test_failed_or_uncommitted_writes_cannot_publish(checkpoint):
    model = MuseForCausalLM(load_muse(checkpoint))
    cm = MuseCacheManager(model.cache_spec, 2, 8, 1)
    seq = Sequence([5, 7])
    with pytest.raises(ValueError):
        cm.save_prefix_state(seq)
    cm.allocate(seq, 3)
    with pytest.raises(ValueError):
        cm.save_prefix_state(seq)
    _run(model, cm, seq)
    good = cm.save_prefix_state(seq)
    seq.output_ids = [6]
    pending = cm.view(Batch.from_seqs([seq], is_prefill=False))
    t = torch.ones(1, 2, 8)
    pending.append_kv(0, 0, t, t)
    with pytest.raises(RuntimeError, match="inconsistent"):
        cm.save_prefix_state(seq)
    for layer in (1, 2, 3):
        pending.append_kv(layer, 0, t, t)
    seq.num_computed = 3
    with pytest.raises(RuntimeError, match="incomplete"):
        cm.save_prefix_state(seq)
    cm.load_prefix_state(seq, good)
    with pytest.raises(RuntimeError, match="stale"):
        pending.forward_done([1])
    assert cm.save_prefix_state(seq).num_tokens == 2
    cm.free(seq)
    cm.check_idle()


def test_foreign_snapshot_invalid_payload_and_insufficient_pages(checkpoint):
    model = MuseForCausalLM(load_muse(checkpoint))
    cm = MuseCacheManager(model.cache_spec, 4, 2, 2)
    source = Sequence([5, 6, 7])
    cm.allocate(source, 3)
    _run(model, cm, source)
    saved = cm.save_prefix_state(source)
    other = MuseCacheManager(model.cache_spec, 2, 2, 1)
    target = Sequence(source.prompt_ids)
    other.allocate(target, 3)
    with pytest.raises(ValueError, match="foreign"):
        other.load_prefix_state(target, saved)
    other.free(target)
    other.check_idle()
    with pytest.raises(ValueError):
        cm.load_prefix_state(target, saved)
    cm.allocate(target, 2)
    with pytest.raises(ValueError, match="capacity"):
        cm.load_prefix_state(target, saved)
    cm.allocate(target, 3)
    for bad in (saved.rows[:-1], saved.rows.bfloat16(), saved.rows.to("meta")):
        with pytest.raises(ValueError, match="invalid Muse ring"):
            cm.load_prefix_state(target, replace(saved, rows=bad))
    assert target.num_computed == 0
    assert all(not t[target.state_slot].count_nonzero() for t in cm.local_k.values())
    cm.free(target)
    cm.free(source)
    cm.check_idle()


def test_shared_global_pages_and_private_sliding_forks(checkpoint):
    from engine.cache.prefix import PrefixStore

    model = MuseForCausalLM(load_muse(checkpoint))
    cm = MuseCacheManager(model.cache_spec, 16, 16, 2)
    store = PrefixStore(cm, interval=32, max_entries=2)
    ids = list(range(32))
    source = Sequence(ids + [45])
    cm.allocate(source, 33)
    for start in (0, 16):
        batch = Batch.single(ids[start : start + 16], start, is_prefill=True)
        batch.seqs = [source]
        model.forward(batch, cm.view(batch))
        source.num_computed += 16
        if start == 0:
            earlier = cm.save_prefix_state(source)
    assert store.publish(source)
    target = Sequence(ids + [45])
    cm.allocate(target, 33)
    assert store.restore(target) == 32
    assert target.kv_blocks[:2] == source.kv_blocks[:2]
    assert target.state_slot != source.state_slot
    with pytest.raises(ValueError, match="shared KV"):
        cm.load_prefix_state(target, earlier)
    store.clear()
    assert torch.equal(_run(model, cm, source), _run(model, cm, target))
    cm.free(source)
    cm.free(target)
    cm.check_idle()
