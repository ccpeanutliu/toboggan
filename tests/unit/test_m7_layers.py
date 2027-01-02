"""Check real projections, local cache state and KV replication."""

from dataclasses import replace

import pytest
import torch

from engine.cache.contiguous import SequenceCache
from engine.kernels.reference.muse_attention import muse_attention
from engine.loader.muse import MuseWeights, load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from engine.models.qwen3_8 import Qwen3_8ForCausalLM
from engine.parallel.layers import ShardPlan
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module")
def qwen(tiny_qwen3_8):
    return load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)[0]


@pytest.fixture(scope="module")
def muse(tmp_path_factory):
    root = tmp_path_factory.mktemp("tp-muse")
    build_tiny_muse().save_pretrained(root)
    return MuseForCausalLM(load_muse(root, torch.float32))


@pytest.mark.parametrize("size", [1, 2, 4])
@torch.inference_mode()
def test_qwen_rank_local_cache_after_prefill_and_decode(qwen, size):
    plans = [ShardPlan.for_model(qwen.cfg, r, size) for r in range(size)]
    shards = []
    for plan in plans:
        local = Qwen3_8ForCausalLM(plan.local_config(qwen.cfg), qwen.K)
        local.load_state_dict(plan.weights(qwen.cfg, qwen.state_dict()), strict=True)
        shards.append(local)
    if size == 4:
        assert [len(p.queries) for p in plans] == [2, 1, 2, 1]
        assert [p.keys.start for p in plans] == [0, 0, 1, 1]
    assert [h for p in plans for h in p.queries] == list(range(6))
    cache = SequenceCache.for_model(qwen, 16)
    caches = [SequenceCache.for_model(m, 16) for m in shards]
    gen = torch.Generator().manual_seed(3)

    def step(model, c, x, cos, sin):
        length = len(x)
        gdn = model.layers[0].linear_attn(x, [(0, length)], c, length > 1)
        attn = model.layers[3].self_attn(x, [(0, length)], cos, sin, c)
        c.forward_done([length])
        return gdn, attn, model.layers[0].mlp(x)

    for length in (7, 1, 1):
        x = torch.randn(length, 64, generator=gen)
        pos = torch.arange(cache.num_tokens, cache.num_tokens + length)
        cos, sin = qwen.K.rope_cos_sin(pos, qwen.inv_freq, x.dtype)

        full = step(qwen, cache, x, cos, sin)
        pieces = [step(m, c, x, cos, sin) for m, c in zip(shards, caches, strict=True)]
        for index, target in enumerate(full):
            torch.testing.assert_close(sum(piece[index] for piece in pieces), target)
        state = cache.gdn_state(0, 0)
        for p, c in zip(plans, caches, strict=True):
            for key in ("_k", "_v"):
                got = getattr(c, key)[3]
                expected = getattr(cache, key)[3][:, p.keys.start : p.keys.stop]
                torch.testing.assert_close(got, expected)
            local = c.gdn_state(0, 0)
            torch.testing.assert_close(local.conv, p.packed_gdn(qwen.cfg, state.conv))
            torch.testing.assert_close(local.recurrent, state.recurrent.chunk(size)[p.rank])


@pytest.mark.parametrize("size", [1, 2, 4])
def test_muse_sliding_and_global_projections(muse, size):
    full = muse.ops
    ids = torch.arange(13)
    x = full.embed(ids)
    for rank in range(size):
        p = ShardPlan.for_model(full.cfg, rank, size)
        local = MuseForCausalLM(
            MuseWeights(p.local_config(full.cfg), p.weights(full.cfg, full.state), 0)
        )
        assert (
            local.cache_spec.state_bytes_per_seq * min(size, 2)
            == muse.cache_spec.state_bytes_per_seq
        )
        assert (
            local.cache_spec.kv_bytes_per_token * min(size, 2) == muse.cache_spec.kv_bytes_per_token
        )
        for layer, window in [(0, 2048), (3, None)]:
            q, k, v = full.qkv(layer, x, ids)
            expected = muse_attention(q, k, v, start=0, window=window)
            q, k, v = local.ops.qkv(layer, x, ids)
            got = muse_attention(q, k, v, start=0, window=window)
            torch.testing.assert_close(got, expected[:, p.queries.start : p.queries.stop])


def test_reject_unknown_projection_and_unsupported_layout(qwen):
    cfg = qwen.cfg
    p = ShardPlan.for_model(cfg, 1, 2)
    with pytest.raises(ValueError, match="unrecognized"):
        p.weights(cfg, {"unknown.weight": torch.ones(1)})
    with pytest.raises(ValueError, match="head"):
        p.local_config(replace(cfg, num_attention_heads=5))
    with pytest.raises(ValueError, match="GDN"):
        ShardPlan.for_model(replace(cfg, linear_num_key_heads=3), 1, 2)
    with pytest.raises(ValueError, match="KV replication"):
        ShardPlan.for_model(replace(cfg, num_key_value_heads=3), 1, 4)
