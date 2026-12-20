"""驗證 LLMEngine.generate 在批次驗證失敗時不會留下半套已加入的 request。"""

from __future__ import annotations

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams, Sequence
from engine.loader.safetensors import load_qwen3_8

INVALID_CASES = [
    "out_of_vocab",
    "params_too_short",
    "params_too_long",
    "empty_prompt",
    "length_overflow",
    "invalid_seed",
]


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    m, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    return m


def make_engine(
    model,
    blocks: int = 32,
    bs: int = 8,
    seqs: int = 2,
    tokens: int = 64,
    max_len: int = 32,
    seed: int = 7,
) -> LLMEngine:
    return LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=blocks,
            block_size=bs,
            seed=seed,
            scheduler=SchedulerConfig(
                max_num_seqs=seqs, max_num_batched_tokens=tokens, max_model_len=max_len
            ),
        ),
    )


def _make_bad_batch(
    case: str, eng: LLMEngine
) -> tuple[
    list[list[int]],
    SamplingParams | list[SamplingParams],
    type[Exception] | tuple[type[Exception], ...],
]:
    """構造前面合法、後面才出錯的批次輸入，確保不會提前把前面的 sequence 塞進 scheduler。"""
    ok_params = SamplingParams(max_tokens=4, ignore_eos=True)
    if case == "out_of_vocab":
        return [[1, 2, 3], [4, eng.model.cfg.vocab_size]], ok_params, ValueError
    if case == "params_too_short":
        return [[1, 2, 3], [4, 5]], [ok_params], ValueError
    if case == "params_too_long":
        return [[1, 2, 3], [4, 5]], [ok_params, ok_params, ok_params], ValueError
    if case == "empty_prompt":
        return [[1, 2, 3], []], ok_params, ValueError
    if case == "length_overflow":
        overflow = [1] * (eng.scheduler.config.max_model_len + 1)
        return [[1, 2, 3], overflow], ok_params, ValueError
    if case == "invalid_seed":
        bad_seed = SamplingParams(max_tokens=4, ignore_eos=True, seed=2**80)
        return (
            [[1, 2, 3], [4, 5]],
            [ok_params, bad_seed],
            (ValueError, OverflowError, RuntimeError),
        )
    raise AssertionError(f"未知測試案例：{case}")


@pytest.mark.parametrize("case", INVALID_CASES)
def test_failed_generate_preserves_existing_running_and_waiting_work(model, case):
    """引擎已有 running 與 waiting 工作時，失敗的 generate 不能改動既有排程、資源與亂數狀態。"""
    eng = make_engine(model, blocks=32, bs=8, seqs=2, tokens=64, max_len=32, seed=11)
    greedy = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    r1 = eng.add_request([1, 2, 3], greedy)
    r2 = eng.add_request([4, 5, 6, 7], greedy)
    w1 = eng.add_request([8, 9, 10], greedy)
    eng.step()  # max_num_seqs=2：前兩條進 running，第三條留在 waiting

    assert eng.scheduler.running == [r1, r2]
    assert list(eng.scheduler.waiting) == [w1]

    running_before = list(eng.scheduler.running)
    waiting_before = list(eng.scheduler.waiting)
    free_blocks_before = eng.cache.num_free_blocks
    free_slots_before = eng.cache.num_free_slots
    num_steps_before = eng.num_steps
    resources_before = [
        (s, s.status, s.num_computed, list(s.kv_blocks), s.state_slot, list(s.output_ids))
        for s in running_before + waiting_before
    ]
    saved_rng = eng.sampler.generator.get_state().clone()

    bad_prompts, bad_params, expected_exc = _make_bad_batch(case, eng)
    with pytest.raises(expected_exc):
        eng.generate(bad_prompts, bad_params)

    # 確認 waiting/running 物件、cache 剩餘資源、既有 sequence 狀態與共享 RNG 都原封不動
    assert eng.scheduler.running == running_before
    assert list(eng.scheduler.waiting) == waiting_before
    assert eng.cache.num_free_blocks == free_blocks_before
    assert eng.cache.num_free_slots == free_slots_before
    assert eng.num_steps == num_steps_before
    for seq, status, num_computed, kv_blocks, state_slot, output_ids in resources_before:
        assert seq.status == status
        assert seq.num_computed == num_computed
        assert seq.kv_blocks == kv_blocks
        assert seq.state_slot == state_slot
        assert seq.output_ids == output_ids
    assert torch.equal(eng.sampler.generator.get_state(), saved_rng)

    # 接著把原本的工作跑完，確認最後 cache 完整歸零
    while eng.has_unfinished():
        eng.step()
    assert all(s.finish_reason == "length" for s in (r1, r2, w1))
    eng.cache.check_idle()


@pytest.mark.parametrize("case", INVALID_CASES)
def test_failed_generate_on_idle_leaves_no_stray_work(model, monkeypatch, case):
    """空閒引擎的 generate 失敗後不能殘留孤兒 sequence，下一次合法取樣要與全新引擎完全一致。"""
    eng = make_engine(model, blocks=32, bs=8, seqs=4, tokens=64, max_len=32, seed=42)
    fresh = make_engine(model, blocks=32, bs=8, seqs=4, tokens=64, max_len=32, seed=42)
    saved_rng = eng.sampler.generator.get_state().clone()

    bad_prompts, bad_params, expected_exc = _make_bad_batch(case, eng)
    with pytest.raises(expected_exc):
        eng.generate(bad_prompts, bad_params)

    assert not eng.has_unfinished()
    assert eng.scheduler.running == []
    assert list(eng.scheduler.waiting) == []
    assert eng.num_steps == 0
    assert torch.equal(eng.sampler.generator.get_state(), saved_rng)
    eng.cache.check_idle()

    # 攔截每次 step 實際執行的 batch，確認沒有任何殘留 sequence 被偷偷排進去
    stepped: set[Sequence] = set()
    real_step = eng.step

    def tracked_step() -> list[Sequence]:
        done = real_step()
        stepped.update(eng.last_batch)
        return done

    monkeypatch.setattr(eng, "step", tracked_step)

    valid_prompts = [[1, 2, 3], [4, 5, 6, 7]]
    valid_params = SamplingParams(temperature=0.8, max_tokens=5, ignore_eos=True)
    got = eng.generate(valid_prompts, valid_params)
    expected = fresh.generate(valid_prompts, valid_params)

    assert stepped == set(got)
    assert [s.output_ids for s in got] == [s.output_ids for s in expected]
    assert torch.equal(eng.sampler.generator.get_state(), fresh.sampler.generator.get_state())
    assert eng.num_steps == fresh.num_steps
    eng.cache.check_idle()
    fresh.cache.check_idle()
