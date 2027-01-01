"""Integration at actual allocation, scheduler and forward boundaries."""

from dataclasses import replace

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8

P = SamplingParams(max_tokens=6, temperature=0, ignore_eos=True)
CFG = EngineConfig(
    num_kv_blocks=32,
    block_size=4,
    scheduler=SchedulerConfig(max_model_len=48, max_num_seqs=3),
    prefix_entries=4,
    prefix_interval=8,
)


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    return load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)[0]


def finish(engine, prompt, scope="default"):
    seq = engine.add_request(prompt, P)
    seq.prefix_scope = scope
    for _ in range(100):
        if seq.finished:
            assert not seq.error
            return seq
        engine.step()
    pytest.fail("scheduler stalled")


@pytest.mark.parametrize("size,hit", [(7, 0), (8, 0), (9, 8), (16, 8), (17, 16)])
def test_exact_boundary_and_isolation(model, size, hit):
    engine = LLMEngine(model, CFG)
    prompt = list(range(size))
    ref = finish(LLMEngine(model, replace(CFG, prefix_entries=0)), prompt)
    for scope, expected in [("a", 0), ("b", 0), ("a", hit)]:
        seq = finish(engine, prompt, scope)
        assert (seq.output_ids, seq.finish_reason) == (ref.output_ids, ref.finish_reason)
        assert seq.prefix_hit_tokens == expected
    engine.cache.prefix.clear()
    engine.cache.check_idle()


def test_cancel_restore_failure_then_new_branch(model, monkeypatch):
    e = LLMEngine(model, CFG)
    prompt = list(range(18))
    s = e.add_request(prompt, P)
    e.step()
    assert s.num_computed == 8
    e.abort(s)
    with monkeypatch.context() as m:

        def fail(*args):
            raise RuntimeError("injected")

        m.setattr(e.cache, "load_prefix_state", fail)
        s = e.add_request(prompt, P)
        assert e.step() == [s] and s.finish_reason == "error"
    new = finish(e, prompt)
    assert new.prefix_hit_tokens == 8
    assert (
        new.output_ids
        == finish(LLMEngine(model, replace(CFG, prefix_entries=0)), prompt).output_ids
    )
    e.cache.prefix.clear()
    e.cache.check_idle()


def test_evict_and_recompute_under_pressure(model):
    e = LLMEngine(model, replace(CFG, num_kv_blocks=12, num_state_slots=1))
    seqs = [e.add_request([i] * 40, P) for i in [3, 4, 3]]
    for _ in range(100):
        if not e.has_unfinished():
            break
        e.step()
    assert all(s.finished and not s.error for s in seqs)
    assert seqs[0].output_ids == seqs[2].output_ids
    assert e.cache.prefix.stats.evictions > 0
    e.cache.prefix.clear()
    e.cache.check_idle()


@pytest.mark.parametrize(
    "changes",
    [
        {"prefix_interval": 7},
        {"prefix_interval": 0},
        {"prefix_entries": -1},
        {"prefix_interval": 8196},
    ],
)
def test_invalid_config(model, changes):
    with pytest.raises(ValueError, match="prefix"):
        LLMEngine(model, replace(CFG, **changes))
