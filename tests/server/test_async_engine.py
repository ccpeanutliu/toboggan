"""AsyncEngine：engine 在另一條 thread 跑，asyncio 端送 request、收 token、取消、過載。"""

from __future__ import annotations

import asyncio
import random

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from engine.server.async_engine import AsyncEngine, EngineOverloaded

GREEDY = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    m, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    return m


def make(model, max_queued=64, seqs=4) -> AsyncEngine:
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=128,
            block_size=8,
            scheduler=SchedulerConfig(
                max_num_seqs=seqs, max_num_batched_tokens=256, max_model_len=256
            ),
        ),
    )
    return AsyncEngine(eng, max_queued=max_queued)


def prompts(n, seed=0):
    rng = random.Random(seed)
    return [[rng.randrange(1, 500) for _ in range(rng.randrange(1, 40))] for _ in range(n)]


async def collect(stream):
    tokens, last = [], None
    async for u in stream:
        tokens += u.new_token_ids
        last = u
    return tokens, last


def test_concurrent_requests_match_running_alone(model):
    ps = prompts(10)
    alone = [greedy(model, p, 16, stop_at_eos=False) for p in ps]

    async def main():
        ae = make(model)
        ae.start()
        try:
            streams = [ae.submit(p, GREEDY) for p in ps]
            return await asyncio.gather(*(collect(s) for s in streams)), ae
        finally:
            ae.stop()

    results, ae = asyncio.run(main())
    assert [r[0] for r in results] == alone
    assert all(r[1].finish_reason == "length" and r[1].num_output_tokens == 16 for r in results)
    ae.engine.cache.check_idle()


def test_abort_frees_the_cache_and_ends_the_stream(model):
    async def main():
        ae = make(model)
        ae.start()
        try:
            long = ae.submit(
                [1, 2, 3], SamplingParams(temperature=0, max_tokens=200, ignore_eos=True)
            )
            got = []
            async for u in long:
                got += u.new_token_ids
                if len(got) >= 3:
                    long.abort()
            assert u.finished and u.finish_reason == "abort"
            assert 3 <= len(got) < 200
            # 另一個 request 照常完成
            tokens, last = await collect(ae.submit([4, 5], GREEDY))
            assert last.finish_reason == "length"
            await asyncio.sleep(0.05)
            return ae
        finally:
            ae.stop()

    ae = asyncio.run(main())
    ae.engine.cache.check_idle()


def test_overload_and_validation_errors_come_back_immediately(model):
    async def main():
        ae = make(model, max_queued=2, seqs=1)
        # engine thread 還沒啟動：request 都留在 pending
        ae._loop = asyncio.get_running_loop()
        ae.submit([1], GREEDY)
        ae.submit([1], GREEDY)
        with pytest.raises(EngineOverloaded):
            ae.submit([1], GREEDY)
        with pytest.raises(ValueError, match="max_model_len"):
            make(model).submit([1] * 256, GREEDY)
        with pytest.raises(ValueError, match="詞表"):
            make(model).submit([10**6], GREEDY)

    asyncio.run(main())


def test_a_dead_engine_fails_every_request(model, monkeypatch):
    async def main():
        ae = make(model)

        def boom():
            raise RuntimeError("scheduler broke")

        monkeypatch.setattr(ae.engine, "step", boom)
        ae.start()
        try:
            _, last = await collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error" and "scheduler broke" in str(last.error)
            await asyncio.sleep(0.05)
            assert not ae.healthy
        finally:
            ae.stop()

    asyncio.run(main())


def test_submit_after_the_engine_thread_ended_is_refused(model):
    # 鎖內檢查 _closed：thread 收完 pending 之後才進來的 request 不能留在 pending 沒人處理
    from engine.server.async_engine import EngineDead

    async def main():
        ae = make(model)
        ae.start()
        ae.stop()
        with pytest.raises(EngineDead):
            ae.submit([1, 2], GREEDY)

    asyncio.run(main())
