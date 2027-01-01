"""Muse request isolation across scheduler events, on deterministic CPU weights."""

import pytest
import torch

from engine.cache.muse import MuseCacheManager
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16])
def model(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("muse-engine")
    build_tiny_muse().save_pretrained(path)
    return MuseForCausalLM(load_muse(path, dtype=request.param))


def _engine(model, *, blocks=16, slots=4, chunk=0):
    return LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=blocks,
            block_size=4,
            num_state_slots=slots,
            scheduler=SchedulerConfig(
                max_model_len=24,
                max_num_seqs=4,
                max_num_batched_tokens=chunk or 96,
                chunked_prefill=bool(chunk),
            ),
        ),
    )


def _drain(engine):
    for _ in range(128):
        if not engine.has_unfinished():
            engine.cache.check_idle()
            return
        done = engine.step()
        assert engine.last_step_ran
        assert all(seq.error is None for seq in done)
    pytest.fail("scheduler failed to drain Muse requests")


def _params(n):
    return SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)


def test_dynamic_arrivals_cancellation_and_slot_reuse(model):
    engine = _engine(model, slots=2)
    assert isinstance(engine.cache, MuseCacheManager)
    assert engine.scheduler.eos_token_ids == model.eos_token_ids
    a = engine.add_request([1, 5, 6], _params(10))
    engine.step()
    b = engine.add_request([1, 4, 9, 7, 3], _params(12))
    waiting = engine.add_request([99], _params(3))
    engine.step()
    assert a.status == b.status == "running" and waiting.status == "waiting"
    assert engine.cache.num_free_slots == 0
    engine.step()
    assert engine.last_batch == [a, b]
    slot = b.state_slot
    assert len(b.output_ids) == 2
    for seq in (waiting, b, b):
        engine.abort(seq)
        assert seq.finish_reason == "abort" and seq.state_slot is None and not seq.kv_blocks
    assert not waiting.output_ids
    c = engine.add_request([1, 185, 254, 36], _params(4))
    engine.step()
    assert c.state_slot == slot
    _drain(engine)
    for seq in (a, c):
        assert seq.finish_reason == "length"
        assert seq.output_ids == greedy(
            model, seq.prompt_ids, seq.sampling.max_tokens, stop_at_eos=False
        )
    assert len(b.output_ids) == 2


@pytest.mark.parametrize("chunk", [0, 4])
def test_page_pressure_replays_without_resampling(model, chunk):
    # Four 7-token prompts fill 8 pages. Decode then needs extra pages,
    # so the scheduler must discard and rebuild at least one active request.
    prompts = [[i] * 7 for i in range(4, 8)]
    params = [
        _params(11),
        SamplingParams(max_tokens=10, ignore_eos=True, seed=33),
        _params(10),
        SamplingParams(max_tokens=12, ignore_eos=True, seed=19),
    ]
    refs = []
    single = _engine(model, chunk=chunk)
    for prompt, p in zip(prompts, params, strict=True):
        (ref,) = single.generate([prompt], p)
        assert ref.finish_reason == "length"
        refs.append(ref.output_ids)
    single.cache.check_idle()

    engine = _engine(model, blocks=8, chunk=chunk)
    seqs = [engine.add_request(prompt, p) for prompt, p in zip(prompts, params, strict=True)]
    _drain(engine)
    assert engine.scheduler.num_preemptions > 0
    assert all(seq.finish_reason == "length" for seq in seqs)
    assert [seq.output_ids for seq in seqs] == refs


def test_interrupted_prefill_never_returns_stale_data(model):
    engine = _engine(model, chunk=3, slots=1)
    for token in (11, 4, 255):
        interrupted = engine.add_request([token] * 10, _params(3))
        engine.step()
        assert interrupted.num_computed == 3 and not interrupted.output_ids
        engine.abort(interrupted)
        engine.cache.check_idle()
    prompt = [1, 55, 89, 12, 71]
    survivor = engine.add_request(prompt, _params(7))
    _drain(engine)
    assert (
        survivor.output_ids == _engine(model, chunk=3).generate([prompt], _params(7))[0].output_ids
    )


def test_error_after_local_write_releases_both_pools(model, monkeypatch):
    engine = _engine(model)

    def fail(*args):
        raise RuntimeError("after ring write")

    with monkeypatch.context() as patch:
        patch.setattr(model.ops, "finish", fail)
        broken = engine.generate([[7], [8]], _params(3))
        assert all(s.finish_reason == "error" and isinstance(s.error, RuntimeError) for s in broken)
    engine.cache.check_idle()
    (healthy,) = engine.generate([[10, 22, 31]], _params(6))
    assert healthy.output_ids == greedy(model, healthy.prompt_ids, 6, stop_at_eos=False)
    engine.cache.check_idle()


def test_too_small_pool_and_overlength_rejected(model):
    with pytest.raises(ValueError, match="KV pool"):
        _engine(model, blocks=5)
    engine = _engine(model)
    with pytest.raises(ValueError, match="max_model_len"):
        engine.add_request([1] * 24)
    assert not engine.has_unfinished()
    engine.cache.check_idle()
