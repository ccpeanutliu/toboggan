"""M4-I: interruptible prefill, no partial samples, cache and recovery parity."""

from dataclasses import replace

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from engine.server.__main__ import parse_args


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    return load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)[0]


def make(model, size=4, blocks=32, limit=32):
    return LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=blocks,
            block_size=4,
            scheduler=SchedulerConfig(
                max_model_len=limit,
                max_num_seqs=4,
                max_num_batched_tokens=size,
                chunked_prefill=True,
            ),
        ),
    )


def test_cli_opt_in():
    base = ["--model", "/m"]
    assert not parse_args(base).enable_chunked_prefill
    assert parse_args(base + ["--enable-chunked-prefill"]).enable_chunked_prefill
    assert not parse_args(base + ["--no-enable-chunked-prefill"]).enable_chunked_prefill


def test_decode_between_chunks_no_sampling_until_last_token(model):
    e = make(model)
    p = SamplingParams(max_tokens=4, ignore_eos=True, seed=17)
    old = e.add_request([4, 5], p)
    e.step()
    new = e.add_request(list(range(9)), p)
    initial = new.generator.get_state()
    for end in [4, 8]:
        assert e.step() == []
        assert new.num_computed == end and not new.output_ids
        assert torch.equal(initial, new.generator.get_state())
        before = len(old.output_ids)
        e.step()
        assert len(old.output_ids) == before + 1 and new.num_computed == end
    e.step()
    assert new.num_computed == 9 and len(new.output_ids) == 1
    while e.has_unfinished():
        e.step()
    e.cache.check_idle()


@pytest.mark.parametrize("size", [1, 3, 4, 8, 64])
def test_chunked_cache_matches_whole_and_reuses_cancelled_slot(model, size):
    e = make(model, size=size, blocks=48, limit=96)
    p = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
    prompt = list(range(65))
    a = e.add_request(prompt, p)
    e.step()
    slot = a.state_slot
    e.abort(a)
    assert not a.output_ids
    e.cache.check_idle()
    b = e.add_request(prompt, p)
    whole = LLMEngine(
        model, replace(e.config, scheduler=replace(e.config.scheduler, chunked_prefill=False))
    )
    ref = whole.add_request(prompt, p)
    whole.step()
    while not b.output_ids:
        e.step()
        assert not b.error and b.num_computed <= 65
    assert b.state_slot == slot
    for field in ("k", "v", "conv", "recurrent"):
        for layer, buf in getattr(e.cache, field).items():

            def used(t, s, field=field):
                if field in ("k", "v"):
                    return t[s.kv_blocks].flatten(0, 1)[: len(prompt)]
                return t[s.state_slot]

            torch.testing.assert_close(
                used(buf, b), used(getattr(whole.cache, field)[layer], ref), atol=2e-5, rtol=1e-4
            )
    for eng in (e, whole):
        while eng.has_unfinished():
            eng.step()
        eng.cache.check_idle()
    assert b.output_ids == ref.output_ids


def test_recompute_does_not_repeat_samples(model):
    p = SamplingParams(max_tokens=10, temperature=0, ignore_eos=True)
    ps = [[i] * 7 for i in range(1, 5)]
    e = make(model, blocks=8, limit=24)
    expected = [s.output_ids for s in make(model).generate(ps, p)]
    actual = e.generate(ps, p)
    assert e.scheduler.num_preemptions > 0
    assert all(s.finish_reason == "length" for s in actual)
    assert [s.output_ids for s in actual] == expected
    e.cache.check_idle()


def test_interrupted_chunk_releases_reservations(model, monkeypatch):
    e = make(model)
    a = e.add_request([1] * 11)
    e.step()

    def fail(*args):
        raise ValueError("injected failure")

    with monkeypatch.context() as m:
        m.setattr(model, "forward", fail)
        assert e.step() == [a]
    assert a.finish_reason == "error" and not a.output_ids
    e.cache.check_idle()
    assert e.generate([[1] * 11], SamplingParams(temperature=0, max_tokens=1))[0].finished
    e.cache.check_idle()
