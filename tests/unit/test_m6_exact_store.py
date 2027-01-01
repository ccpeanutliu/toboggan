"""Only identical, same-scope prompts may skip the complete forward."""

import pytest
import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.muse import MuseCacheManager
from engine.cache.prefix import ExactPromptStore
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module", params=("muse", "qwen"))
def model(request, tmp_path_factory, tiny_qwen3_8):
    if request.param == "qwen":
        return load_qwen3_8(tiny_qwen3_8, torch.bfloat16, request_local=True)[0]
    root = tmp_path_factory.mktemp("exact")
    build_tiny_muse().save_pretrained(root)
    return MuseForCausalLM(load_muse(root, torch.bfloat16))


def pool(model):
    cm = getattr(model, "cache_manager_cls", PagedCacheManager)(model.cache_spec, 16, 4, 3)
    return cm, ExactPromptStore(cm, interval=4, max_entries=1)


def allocate(cm, ids, scope="default"):
    seq = Sequence(ids, prefix_scope=scope)
    cm.allocate(seq, len(ids) + 1)
    return seq


def forward(model, cm, seq):
    batch = Batch.from_seqs([seq], is_prefill=not seq.output_ids)
    hidden = model.forward(batch, cm.view(batch))
    seq.num_computed = seq.num_tokens
    return hidden


@pytest.mark.parametrize("n", [8, 11])
@torch.inference_mode()
def test_full_hidden_state_and_private_tail_match_uninterrupted_decode(model, n):
    cm, store = pool(model)
    ids = list(range(7, 7 + n))
    original = allocate(cm, ids)
    hidden = forward(model, cm, original)
    saved = hidden.clone()
    assert store.publish_prompt(original, hidden)
    assert not store.publish_prompt(original, hidden)
    hidden.zero_()
    complete, tail = divmod(n, 4)
    state_bytes = cm.spec.state_bytes_per_seq
    if isinstance(cm, MuseCacheManager):
        state_bytes = state_bytes // cm.spec.window * n
    assert store.state_bytes == state_bytes + tail * cm.spec.kv_bytes_per_token + saved.nbytes
    original.output_ids.append(52)
    reference = forward(model, cm, original)
    forks = [allocate(cm, ids) for _ in range(2)]
    for fork in forks:
        page = fork.kv_blocks[complete]
        for tensor in (*cm.k.values(), *cm.v.values()):
            tensor[page].fill_(float("nan"))
        restored = store.restore_prompt(fork)
        assert torch.equal(restored, saved)
        restored.zero_()  # Must not change a later hit.
        assert fork.num_computed == n and fork.shared_until == original.shared_until == complete * 4
        assert fork.kv_blocks[:complete] == original.kv_blocks[:complete]
        assert page == fork.kv_blocks[complete] != original.kv_blocks[complete]
        for tensor in (*cm.k.values(), *cm.v.values()):
            assert tensor[page, :tail].isfinite().all()
            assert tensor[page, tail:].isnan().all()
    assert store.stats.saves == 1 and store.stats.hits == 2
    assert store.stats.queried_tokens == store.stats.reused_tokens == 2 * n
    cm.free(original)
    store.clear()
    assert store.state_bytes == 0
    for fork, token in zip(forks, (31, 52), strict=True):
        fork.output_ids.append(token)
        assert torch.equal(forward(model, cm, fork), reference) == (token == 52)
        cm.free(fork)
    cm.check_idle()


@torch.inference_mode()
def test_exact_key_scope_boundary_and_eviction(model):
    cm, store = pool(model)
    ids = list(range(8, 15))
    seq = allocate(cm, ids)
    assert not store.publish_prompt(seq, torch.ones(1, 64))
    hidden = forward(model, cm, seq)
    with pytest.raises(ValueError, match="hidden"):
        store.publish_prompt(seq, hidden[0])
    assert store.publish_prompt(seq, hidden)
    cm.free(seq)
    for different, scope in (
        (ids, "other"),
        (ids[:-1], "default"),
        (ids + [66], "default"),
        (ids[:-1] + [66], "default"),
    ):
        miss = allocate(cm, different, scope)
        assert store.restore(miss) == 0 and miss.num_computed == miss.shared_until == 0
        cm.free(miss)
    short = allocate(cm, ids[:4])
    assert not store.publish_prompt(short, forward(model, cm, short))
    cm.free(short)
    hit = allocate(cm, ids)
    assert store.restore(hit) == len(ids)
    with pytest.raises(ValueError, match="fresh"):
        store.restore_prompt(hit)
    new = allocate(cm, ids + [66])
    assert store.publish_prompt(new, forward(model, cm, new))
    assert store.stats.evictions == 1 and len(store) == 1
    cm.free(new)
    hit.output_ids.append(5)
    assert forward(model, cm, hit).isfinite().all()
    cm.free(hit)
    store.clear()
    cm.check_idle()
