"""M2 驗收（tiny-config、CPU、fp32）：

- 混合長度的 N 條 sequence 一起跑，greedy 輸出與逐條單獨跑相同（含搶占後重新 prefill 的情況）
- 跑完 1 萬個 request 後 KV pool 與 state slot pool 回到初始狀態
"""

from __future__ import annotations

import random
import time

import pytest
import torch

from engine.cache.contiguous import SequenceCache
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import Batch, SamplingParams, Sequence
from engine.loader.safetensors import load_qwen3_8


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    m, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    return m


def engine(model, blocks=256, bs=8, seqs=8, tokens=256, max_len=256, seed=0) -> LLMEngine:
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


def prompts(n, seed=0, lengths=(1, 2, 3, 7, 16, 33, 64, 120)):
    rng = random.Random(seed)
    return [[rng.randrange(1, 500) for _ in range(rng.choice(lengths))] for _ in range(n)]


GREEDY = SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)


@pytest.mark.parametrize("blocks", [256, 40], ids=["roomy", "tight"])
def test_batched_greedy_equals_running_alone(model, blocks):
    ps = prompts(16)
    alone = [greedy(model, p, 24, stop_at_eos=False) for p in ps]
    # 輸出要彼此不同、也不是同一個 token 重複，否則 batch 裡的列對調或讀錯別人的 KV 測不出來
    assert len({tuple(a) for a in alone}) == len(alone)
    assert sum(len(set(a)) > 3 for a in alone) >= 14  # 隨機權重下少數 prompt 會一直重複同一個 token
    eng = engine(model, blocks=blocks)
    seqs = eng.generate(ps, GREEDY)
    if blocks == 40:
        assert eng.scheduler.num_preemptions > 0  # 這組要真的有搶占才算測到
    assert [s.output_ids for s in seqs] == alone
    assert all(s.finish_reason == "length" for s in seqs)
    eng.cache.check_idle()
    # 單獨送進 engine 也一樣
    one = engine(model)
    assert [one.generate([p], GREEDY)[0].output_ids for p in ps[:4]] == alone[:4]


def test_paged_forward_matches_the_contiguous_cache(model):
    ids = prompts(1, seed=3, lengths=(50,))[0]
    whole = model.forward(
        Batch.single(ids, 0, True), SequenceCache.for_model(model, 64), all_positions=True
    )
    eng = engine(model, bs=4)
    random.Random(0).shuffle(eng.cache._free_blocks)  # 讓 block 不連續，位置換算錯了才測得出來
    s = Sequence(ids)
    eng.cache.allocate(s, len(ids))
    assert s.kv_blocks != sorted(s.kv_blocks)
    batch = Batch.from_seqs([s], is_prefill=True)
    paged = model.forward(batch, eng.cache.view(batch), all_positions=True)
    assert torch.equal(paged, whole)


def test_seeded_sampling_does_not_depend_on_the_batch(model):
    p = SamplingParams(temperature=0.8, top_p=0.9, top_k=50, seed=7, max_tokens=16, ignore_eos=True)
    target = prompts(1, seed=9)[0]
    alone = engine(model).generate([target], p)[0].output_ids
    others = prompts(6, seed=10)
    eng = engine(model, seed=123)
    mixed = eng.generate(
        others[:3] + [target] + others[3:],
        [SamplingParams(max_tokens=16)] * 3 + [p] + [SamplingParams(max_tokens=16)] * 3,
    )
    assert mixed[3].output_ids == alone


def test_a_failed_step_ends_only_that_batch(model, monkeypatch):
    eng = engine(model, seqs=4)
    first = [eng.add_request(p, GREEDY) for p in prompts(4, seed=1)]
    eng.step()  # 這四條 prefill
    later = [eng.add_request(p, GREEDY) for p in prompts(2, seed=2)]
    calls = {"n": 0}
    real = model.layers[3].forward

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(*a, **k)

    monkeypatch.setattr(model.layers[3], "forward", flaky)
    done = eng.step()  # 第一條 decode batch 失敗
    assert set(done) == set(first)
    assert all(s.finish_reason == "error" and "boom" in str(s.error) for s in first)
    monkeypatch.undo()
    while eng.has_unfinished():
        eng.step()
    assert all(s.finish_reason == "length" for s in later)
    # 失敗的 batch 留下部分更新的 slot；之後拿到這些 slot 的 sequence 輸出仍要正確（slot 配出去時清成 0）
    assert [s.output_ids for s in later] == [
        greedy(model, p, 24, stop_at_eos=False) for p in prompts(2, seed=2)
    ]
    eng.cache.check_idle()


def test_an_interrupt_ends_the_batch_and_propagates(model, monkeypatch):
    eng = engine(model)
    seqs = [eng.add_request(p, GREEDY) for p in prompts(3, seed=5)]

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(model.layers[2], "forward", interrupted)
    with pytest.raises(KeyboardInterrupt):
        eng.step()
    monkeypatch.undo()
    assert all(s.finish_reason == "error" for s in seqs)  # state 部分更新了，不能接著跑
    assert not eng.has_unfinished()
    eng.cache.check_idle()


def test_generate_refuses_to_spin(model):
    eng = engine(model, blocks=32, bs=8, max_len=256)
    hog = Sequence([1])
    eng.cache.allocate(hog, 32 * 8)  # engine 以外的人佔走所有 block
    with pytest.raises(RuntimeError, match="排不出"):
        eng.generate([[1, 2, 3]], GREEDY)


def test_snapshot_and_restore_replay_the_same_logits(model):
    eng = engine(model, bs=4)
    cm = eng.cache
    s = Sequence(prompts(1, seed=4, lengths=(13,))[0])
    cm.allocate(s, s.num_tokens)

    def step(token_ids, prefill=False):
        if token_ids:
            s.output_ids += token_ids
        cm.allocate(s, s.num_uncomputed)
        batch = Batch.from_seqs([s], is_prefill=prefill)
        logits = model.logits(model.forward(batch, cm.view(batch)))
        s.num_computed = s.num_tokens
        return logits

    step([], prefill=True)
    for t in (5, 6, 7):
        step([t])
    h = cm.snapshot_state(s)
    first = [step([t]) for t in (8, 9, 10, 11)]
    cm.restore_state(s, h)
    del s.output_ids[h.num_tokens - len(s.prompt_ids) :]
    again = [step([t]) for t in (8, 9, 10, 11)]
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))


def test_ten_thousand_requests_leave_both_pools_idle(model):
    """1 萬個 request：長短不一、greedy 與取樣混合、部分有 stop token、部分中途 abort，pool 小到會搶占。"""
    rng = random.Random(0)
    eng = engine(model, blocks=48, bs=4, seqs=32, tokens=256, max_len=64)
    cm = eng.cache
    total, added = 10_000, 0
    aborted = {"waiting": 0, "running": 0}
    live: list[Sequence] = []
    reasons: dict[str, int] = {}
    started = time.time()
    while added < total or eng.has_unfinished():
        for _ in range(rng.randrange(0, 40)):
            if added == total:
                break
            params = SamplingParams(
                temperature=rng.choice([0.0, 0.7, 1.0]),
                top_k=rng.choice([0, 20]),
                top_p=rng.choice([1.0, 0.9]),
                seed=rng.choice([None, rng.randrange(1000)]),
                # 少數 request 要求很長的 output，會在 max_model_len 被截斷
                max_tokens=200 if rng.random() < 0.03 else rng.randrange(1, 6),
                stop_token_ids=rng.choice([(), (rng.randrange(1, 500),)]),
            )
            live.append(
                eng.add_request(
                    [rng.randrange(1, 500) for _ in range(rng.randrange(1, 20))], params
                )
            )
            added += 1
        eng.step()
        if live and rng.random() < 0.05:
            victim = rng.choice(live)
            if not victim.finished:
                aborted[victim.status] += 1
                eng.abort(victim)
        for s in live:
            if s.finished:
                reasons[s.finish_reason] = reasons.get(s.finish_reason, 0) + 1
                if s.finish_reason == "length" and s.num_tokens == 64:
                    reasons["max_model_len"] = reasons.get("max_model_len", 0) + 1
        live = [s for s in live if not s.finished]
        # 執行中隨時都要對得起帳：配出去的 block 與 slot 數等於 running sequence 手上的
        running = eng.scheduler.running
        assert cm.num_free_blocks + sum(len(s.kv_blocks) for s in running) == cm.num_blocks
        assert cm.num_free_slots + len(running) == cm.num_slots
    cm.check_idle()
    # 每種情況都要真的出現過
    assert eng.scheduler.num_preemptions > 0
    assert aborted["waiting"] > 0 and aborted["running"] > 0
    assert reasons.get("max_model_len", 0) > 0 and reasons.get("stop", 0) > 0
    assert sum(reasons.get(k, 0) for k in ("stop", "length", "abort")) == total
    print(
        f"\n1 萬個 request：{eng.num_steps} 步、搶占 {eng.scheduler.num_preemptions} 次、"
        f"abort {aborted}、結束原因 {reasons}、{time.time() - started:.1f}s"
    )
