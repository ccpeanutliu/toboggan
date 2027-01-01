"""M5-Muse-F：每層讀回結果對照連續快取，另查常駐空間與請求隔離。"""

from copy import deepcopy

import pytest
import torch

from engine.cache.contiguous import SequenceCache
from engine.cache.muse import MuseCacheManager, muse_cache_spec
from engine.cache.view import CacheFullError
from engine.core.sequence import Batch, Sequence
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module")
def cfg():
    return build_tiny_muse().config.text_config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_only_global_kv_grows_with_page_count(cfg, dtype):
    spec = muse_cache_spec(cfg, dtype)
    assert list(spec.kv_layers) == [0, 1, 2, 3]
    assert spec.sliding_layers == (0, 1, 2)
    assert spec.window == 2048 and not spec.state_shapes
    layer_bytes = 2 * 2 * 8 * dtype.itemsize
    assert spec.kv_bytes_per_token == layer_bytes
    assert spec.state_bytes_per_seq == 3 * 2048 * layer_bytes
    for pages in (2, 16):
        cm = MuseCacheManager(spec, num_blocks=pages, block_size=64, num_slots=2)
        assert not cm.conv and not cm.recurrent
        assert set(cm.k) == set(cm.v) == {3}
        assert set(cm.local_k) == set(cm.local_v) == {0, 1, 2}
        buffers = [t for pool in (cm.k, cm.v, cm.local_k, cm.local_v) for t in pool.values()]
        assert all(t.dtype == dtype for t in buffers)
        expected = (pages * 64 + 3 * 2048 * 2) * layer_bytes
        assert sum(t.nbytes for t in buffers) == spec.capacity_bytes(pages, 64, 2) == expected


def _step(cm, oracles, seqs):
    counts = [s.num_uncomputed for s in seqs]
    for seq, count in zip(seqs, counts, strict=True):
        cm.allocate(seq, count)
    view = cm.view(Batch.from_seqs(seqs, is_prefill=max(counts) > 1))
    for i, seq in enumerate(seqs):
        oracle = oracles[seq]
        start = oracle.num_tokens
        assert view.starts[i] == seq.num_computed == start
        assert view.capacity(i) >= start + counts[i]
        # 輸入與請求、層、絕對起點綁定，換頁、換槽與 batch 亂序都能查出錯置。
        gen = torch.Generator().manual_seed(10000 * seq.prompt_ids[0] + start)
        for layer in range(4):
            kv = torch.randn(counts[i], 2, 2, 8, generator=gen).to(oracle.spec.kv_dtype)
            k, v = kv.unbind(dim=1)
            full = oracle.append_kv(layer, 0, k, v)
            cached = view.append_kv(layer, i, k, v)
            first = max(0, start - 2047) if layer < 3 else 0
            for result, truth in zip(cached, full, strict=True):
                assert torch.equal(result, truth[first:]), (layer, i, start)
        oracle.forward_done([counts[i]])
        seq.num_computed += counts[i]
    view.forward_done(counts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cross_page_and_wrap_twice_against_contiguous_cache(cfg, dtype):
    spec = muse_cache_spec(cfg, dtype)
    cm = MuseCacheManager(spec, num_blocks=69, block_size=64, num_slots=1)
    seq = Sequence([1] * 2047)
    oracles = {seq: SequenceCache(spec, max_tokens=4416)}
    _step(cm, oracles, [seq])
    # 跨窗、單步、整段大於視窗。超長寫入不能先覆蓋同一段開頭還要讀取的舊值。
    for count in (3, 1, 2300, 1, 64):
        seq.output_ids.extend([2] * count)
        _step(cm, oracles, [seq])
    assert seq.num_computed == 4416
    assert cm.num_free_slots == cm.num_free_blocks == 0
    with pytest.raises(CacheFullError):
        cm.allocate(seq, 1)
    cm.free(seq)
    cm.check_idle()


def test_reordered_batch_full_pool_then_slot_reuse(cfg):
    spec = muse_cache_spec(cfg, torch.float32)
    cm = MuseCacheManager(spec, num_blocks=4, block_size=4, num_slots=2)
    a, b, c = Sequence([1] * 5), Sequence([2] * 3), Sequence([3] * 6)
    oracles = {s: SequenceCache(spec, max_tokens=8) for s in (a, b, c)}
    _step(cm, oracles, [a, b])
    assert cm.num_free_blocks == 1 and cm.num_free_slots == 0
    with pytest.raises(CacheFullError):
        cm.allocate(c, 1)
    assert not c.kv_blocks and c.state_slot is None
    b.output_ids += [9, 8]
    a.output_ids.append(7)
    _step(cm, oracles, [b, a])
    assert cm.num_free_blocks == 0
    old_slot = a.state_slot
    cm.free(a)
    b.output_ids.append(6)
    _step(cm, oracles, [c, b])
    assert c.state_slot == old_slot
    c.output_ids.append(7)
    _step(cm, oracles, [c])
    cm.free(b)
    cm.free(c)
    cm.check_idle()


@pytest.mark.parametrize("layer", [0, 3])
def test_stale_view_cannot_write_after_slot_reuse(cfg, layer):
    cm = MuseCacheManager(muse_cache_spec(cfg, torch.float32), 1, 4, 1)
    a, b = Sequence([1]), Sequence([2])
    cm.allocate(a, 1)
    old = cm.view(Batch.from_seqs([a], is_prefill=True))
    cm.free(a)
    cm.allocate(b, 1)
    with pytest.raises(RuntimeError):
        old.append_kv(layer, 0, torch.ones(1, 2, 8), torch.ones(1, 2, 8))
    cm.free(b)
    cm.check_idle()


@pytest.mark.parametrize("layer", [0, 3])
def test_bad_writes_are_rejected_before_buffer_changes(cfg, layer):
    cm = MuseCacheManager(muse_cache_spec(cfg, torch.float32), 1, 4, 1)
    seq = Sequence([1, 2])
    cm.allocate(seq, 2)
    view = cm.view(Batch.from_seqs([seq], is_prefill=True))
    k = torch.ones(2, 2, 8)
    for invalid in (k[:1], k[:, :1], k.bfloat16(), k.to("meta")):
        with pytest.raises(ValueError):
            view.append_kv(layer, 0, k, invalid)
    with pytest.raises(ValueError):
        view.append_kv(4, 0, k, k)
    view.append_kv(layer, 0, k, -k)
    with pytest.raises(RuntimeError):
        view.append_kv(layer, 0, -k, k)
    with pytest.raises(RuntimeError):
        view.forward_done([2])
    for other in range(4):
        if other != layer:
            view.append_kv(other, 0, k, -k)
    view.forward_done([2])
    with pytest.raises(RuntimeError):
        view.append_kv(layer, 0, k, k)
    cm.free(seq)
    cm.check_idle()


def test_release_dimensions_predict_182_mib_per_8192_token_slot(cfg):
    # 只用固定快照 4bc2b405 的形狀計帳，不配置真模型，也不代表實測峰值。
    release = deepcopy(cfg)
    release.num_hidden_layers = 52
    release.layer_types = [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ] * 13
    release.layer_rope_theta = [500000.0, 500000.0, 500000.0, 0] * 13
    release.head_dim = 128
    spec = muse_cache_spec(release, torch.bfloat16)
    assert spec.state_bytes_per_seq == 78 * 2**20
    assert spec.kv_bytes_per_token == 13 * 1024
    assert spec.capacity_bytes(128, 64, 1) == 182 * 2**20


def test_ring_cannot_be_rolled_back_with_gdn_snapshot(cfg):
    cm = MuseCacheManager(muse_cache_spec(cfg, torch.float32), 1, 4, 1)
    seq = Sequence([1])
    cm.allocate(seq, 1)
    with pytest.raises(NotImplementedError):
        cm.snapshot_state(seq)
    cm.free(seq)
    cm.check_idle()


def test_invalid_cache_layouts(cfg):
    config = deepcopy(cfg)
    config.layer_types = ["sliding_attention"] * 4
    with pytest.raises(ValueError):
        muse_cache_spec(config, torch.float32)
    config.layer_types[-1] = "unknown"
    with pytest.raises(ValueError):
        muse_cache_spec(config, torch.float32)
    with pytest.raises(ValueError):
        muse_cache_spec(cfg, torch.float16)
    with pytest.raises(ValueError):
        muse_cache_spec(cfg, torch.bfloat16).capacity_bytes(0, 64, 1)


def test_skipping_absolute_positions_is_not_replay(cfg):
    cm = MuseCacheManager(muse_cache_spec(cfg, torch.float32), 1, 4, 1)
    seq = Sequence([1, 2])
    cm.allocate(seq, 2)
    seq.num_computed = 1
    view = cm.view(Batch.from_seqs([seq], is_prefill=False))
    for layer in (0, 3):
        with pytest.raises(RuntimeError):
            view.append_kv(layer, 0, torch.ones(1, 2, 8), torch.ones(1, 2, 8))
    cm.free(seq)
    cm.check_idle()
