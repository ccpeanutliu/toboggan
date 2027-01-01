"""M6-D2：Qwen 跨請求共用 KV 頁，卷積與 recurrent 狀態各自續算。"""

from dataclasses import replace

import pytest
import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.prefix import PrefixStore
from engine.core.greedy import greedy
from engine.core.sequence import Batch, Sequence
from engine.loader.safetensors import load_qwen3_8


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16])
def model(tiny_qwen3_8, request):
    return load_qwen3_8(tiny_qwen3_8, request.param, request_local=True)[0]


def _start(model):
    cm = PagedCacheManager(model.cache_spec, num_blocks=48, block_size=16, num_slots=3)
    return cm, PrefixStore(cm, interval=64, max_entries=2)


def _allocate(cm, ids):
    seq = Sequence(ids)
    cm.allocate(seq, len(ids) + 4)
    return seq


@torch.inference_mode()
def _step(model, cm, seq, ids, *, prefill=True):
    batch = Batch.single(ids, seq.num_computed, is_prefill=prefill)
    batch.seqs = [seq]
    hidden = model.forward(batch, cm.view(batch))
    seq.num_computed += len(ids)
    return model.logits(hidden)


def _finish(model, cm, seq):
    scores = _step(model, cm, seq, seq.prompt_ids[seq.num_computed :])
    for i in range(4):
        token = int(scores.argmax())
        seq.output_ids.append(token)
        if i < 3:
            scores = _step(model, cm, seq, [token], prefill=False)
    assert seq.output_ids == greedy(model, seq.prompt_ids, 4, stop_at_eos=False)


def test_two_checkpoints_private_branches_and_cancellation(model):
    cm, store = _start(model)
    ids = torch.randint(4, 200, (128,), generator=torch.Generator().manual_seed(27)).tolist()
    producer = _allocate(cm, ids + [12, 13, 14])
    for n in (64, 128):
        _step(model, cm, producer, ids[n - 64 : n])
        assert store.publish(producer)
    assert store.state_bytes == 2 * model.cache_spec.state_bytes_per_seq
    _finish(model, cm, producer)
    # Cancel a hit, then reuse the released private slot for a different branch.
    cancelled = _allocate(cm, ids + [47])
    assert store.restore(cancelled) == 128
    slot = cancelled.state_slot
    cm.free(cancelled)
    short = _allocate(cm, ids[:64] + [240] + ids[65:] + [32])
    long = _allocate(cm, ids + [52])
    assert short.state_slot == slot
    assert store.restore(short) == 64
    assert store.restore(long) == 128
    assert len({s.state_slot for s in (producer, short, long)}) == 3
    assert short.kv_blocks[:4] == producer.kv_blocks[:4]
    assert long.kv_blocks[:8] == producer.kv_blocks[:8]
    cm.free(producer)
    store.clear()
    for seq in (long, short):
        _finish(model, cm, seq)
        cm.free(seq)
    cm.check_idle()


def test_preempt_release_and_replay_generated_token(model):
    cm, store = _start(model)
    seq = _allocate(cm, list(range(4, 90)))
    _step(model, cm, seq, seq.prompt_ids[:64])
    assert store.publish(seq)
    scores = _step(model, cm, seq, seq.prompt_ids[64:])
    seq.output_ids.append(int(scores.argmax()))
    expected = _step(model, cm, seq, seq.output_ids, prefill=False)
    cm.free(seq)
    seq.num_computed = 0
    cm.allocate(seq, seq.num_tokens)
    assert store.restore(seq) == 64
    assert torch.equal(_step(model, cm, seq, seq.prompt_ids[64:]), scores)
    assert torch.equal(_step(model, cm, seq, seq.output_ids, prefill=False), expected)
    cm.free(seq)
    store.clear()
    cm.check_idle()


def test_failed_branch_released_without_corrupting_checkpoint(model, monkeypatch):
    cm, store = _start(model)
    ids = list(range(4, 89))
    seq = _allocate(cm, ids)
    _step(model, cm, seq, ids[:64])
    assert store.publish(seq)
    cm.free(seq)
    failed = _allocate(cm, ids)
    assert store.restore(failed) == 64
    batch = Batch.from_seqs([failed], is_prefill=True)
    view = cm.view(batch)
    get_state = view.gdn_state

    def interrupt(layer, index):
        if layer == model.cfg.gdn_layers[1]:
            raise RuntimeError("interrupted GDN")
        return get_state(layer, index)

    monkeypatch.setattr(view, "gdn_state", interrupt)
    with pytest.raises(RuntimeError, match="interrupted GDN"), torch.inference_mode():
        model.forward(batch, view)
    assert view.broken
    cm.free(failed)
    retry = _allocate(cm, ids)
    assert store.restore(retry) == 64
    _finish(model, cm, retry)
    cm.free(retry)
    store.clear()
    cm.check_idle()


def test_invalid_gdn_snapshot_rejected_before_any_copy(model):
    cm, store = _start(model)
    ids = list(range(4, 75))
    source = Sequence(ids)
    with pytest.raises(ValueError):
        cm.save_prefix_state(source)
    cm.allocate(source, len(ids))
    with pytest.raises(ValueError):
        cm.save_prefix_state(source)
    _step(model, cm, source, ids[:64])
    state = cm.save_prefix_state(source)
    assert state.nbytes == model.cache_spec.state_bytes_per_seq
    assert all(t.dtype == model.dtype for t in state.conv.values())
    assert all(t.dtype == torch.float32 for t in state.recurrent.values())
    other, _ = _start(model)
    foreign = _allocate(other, ids)
    with pytest.raises(ValueError, match="foreign"):
        other.load_prefix_state(foreign, state)
    other.free(foreign)
    other.check_idle()

    seq = Sequence(ids)
    cm.allocate(seq, 32)
    with pytest.raises(ValueError, match="capacity"):
        cm.load_prefix_state(seq, state)
    cm.allocate(seq, len(ids))
    layer = max(state.recurrent)
    t = state.recurrent[layer]
    for bad in (
        replace(state, conv={}),
        replace(state, recurrent={}),
        replace(state, num_tokens=len(ids) + 1),
        *(
            replace(state, recurrent=state.recurrent | {layer: value})
            for value in (t[:1], t.to("meta"), t.bfloat16())
        ),
    ):
        with pytest.raises(ValueError):
            cm.load_prefix_state(seq, bad)
        assert seq.num_computed == 0
        assert all(
            not p[seq.state_slot].count_nonzero()
            for p in (*cm.conv.values(), *cm.recurrent.values())
        )
    cm.load_prefix_state(seq, state)
    assert seq.num_computed == 64
    with pytest.raises(ValueError, match="fresh"):
        cm.load_prefix_state(seq, state)
    cm.free(source)
    cm.free(seq)
    store.clear()
    cm.check_idle()
