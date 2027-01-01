"""Muse text model against the full HF conditional generator, not a text-only proxy."""

import json

import pytest
import torch
from transformers import MuseGlimmerForConditionalGeneration

from engine.cache.contiguous import SequenceCache
from engine.cache.muse import MuseCacheManager
from engine.core.greedy import greedy
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse
from tools.golden.muse import _capture


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("muse-model")
    build_tiny_muse().save_pretrained(root)
    return root


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16])
def pair(checkpoint, request):
    hf = MuseGlimmerForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=request.param,
        attn_implementation="eager",
        local_files_only=True,
        use_kernels=False,
    ).eval()
    model = MuseForCausalLM(load_muse(checkpoint, dtype=request.param))
    return hf, model


@torch.inference_mode()
def test_full_capture_then_cached_media_ids(pair):
    hf, model = pair
    assert model.cfg.eos_token_ids == model.eos_token_ids == (2, 3)
    assert model.request_local
    cache = SequenceCache.for_model(model, 16)
    hf_cache = None
    # Media placeholders can be randomly generated even in pure text.
    # HF replaces them with ID 0 during lookup without mutating the request.
    for ids in ([1, 5, 9, 2], [254], [255], [5]):
        expected, hf_cache = _capture(hf, torch.tensor(ids), use_cache=True, cache=hf_cache)
        batch = Batch.single(ids, cache.num_tokens, is_prefill=len(ids) > 1)
        captured = {}
        x = model.forward(batch, cache, all_positions=True, capture=captured)
        captured["logits"] = model.logits(x, all_positions=True)
        assert batch.input_ids.tolist() == ids
        assert captured.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(captured[key], expected[key], rtol=0, atol=0)


@torch.inference_mode()
def test_greedy_vs_hf_until_stop_or_cap(pair):
    hf, model = pair
    ids = [1, 123]
    expected = []
    cache = None
    tokens = torch.tensor([ids])
    for _ in range(8):
        output = hf(input_ids=tokens, use_cache=True, cache=cache)
        cache = output.cache
        tokens = output.logits[:, -1].argmax(-1, keepdim=True)
        expected.append(int(tokens.item()))
        if expected[-1] in hf.generation_config.eos_token_id:
            break
    assert greedy(model, ids, 8, model.eos_token_ids) == expected


@torch.inference_mode()
def test_chunked_paged_decode_matches_contiguous(pair):
    _, model = pair
    cm = MuseCacheManager(model.cache_spec, 5, 4, 1)
    contiguous = SequenceCache.for_model(model, 20)
    seq = Sequence([1, 23, 52, 5, 77, 54, 40, 33])
    for ids, prefill in (
        (seq.prompt_ids[:5], True),
        (seq.prompt_ids[5:], True),
        ([254], False),
        ([8], False),
    ):
        batch = Batch.single(ids, seq.num_computed, is_prefill=prefill)
        batch.seqs = [seq]
        cm.allocate(seq, len(ids))
        x = model.forward(batch, cm.view(batch))
        y = model.forward(batch, contiguous)
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        seq.num_computed += len(ids)
    cm.free(seq)
    cm.check_idle()


def test_partial_failure_poison_and_prevalidation(pair, monkeypatch):
    _, model = pair
    cache = SequenceCache.for_model(model, 3)
    for bad in (
        Batch.single([1, 2], 0, False),
        Batch.single([1, 2, 3, 4], 0, True),
        Batch.single([256], 0, True),
    ):
        with pytest.raises(ValueError):
            model.forward(bad, cache)
    batch = Batch.single([1, 2, 3], 0, True)
    batch.positions[1] = 2
    with pytest.raises(ValueError, match="contiguous"):
        model.forward(batch, cache)
    assert cache.num_tokens == 0 and not cache.broken

    def fail(*args):
        raise RuntimeError("injected after write")

    monkeypatch.setattr(model.ops, "finish", fail)
    batch = Batch.single([1], 0, True)
    with pytest.raises(RuntimeError, match="injected"):
        model.forward(batch, cache)
    with pytest.raises(ValueError, match="broken"):
        model.forward(batch, cache)


@pytest.mark.parametrize("key", ["video_token_id", "image_token_id"])
def test_reject_conflicting_media_mapping(checkpoint, tmp_path, key):
    config = json.loads((checkpoint / "config.json").read_text())
    config[key] = 99
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="media"):
        load_muse(tmp_path)
