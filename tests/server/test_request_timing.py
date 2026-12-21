"""Request 計時與 Prometheus histogram 測試：以可控假時鐘驗證排隊與推論時間分離。"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
import torch

import engine.core.engine as engine_mod
import engine.server.async_engine as async_engine_mod
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from engine.server.async_engine import AsyncEngine
from engine.server.metrics import Metrics

LABELS = {"model_name": "tiny", "engine": "0"}


class FakeClock:
    """只替換模組內部的 monotonic 參考，不影響 asyncio 共用的 time.monotonic。"""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    m, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    return m


def install_fake_clock(monkeypatch, start: float = 0.0) -> FakeClock:
    clock = FakeClock(start)
    monkeypatch.setattr(engine_mod, "monotonic", clock)
    monkeypatch.setattr(async_engine_mod, "monotonic", clock)
    assert time.monotonic is not clock
    return clock


def make_engine(
    model,
    *,
    num_kv_blocks: int = 128,
    block_size: int = 8,
    max_num_seqs: int = 4,
    max_model_len: int = 256,
) -> AsyncEngine:
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=num_kv_blocks,
            block_size=block_size,
            scheduler=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=256,
                max_model_len=max_model_len,
            ),
        ),
    )
    return AsyncEngine(eng, max_queued=64)


async def collect(stream):
    tokens, last = [], None
    async for u in stream:
        tokens += u.new_token_ids
        last = u
    return tokens, last


def hist_stats(metrics: Metrics, name: str) -> tuple[float, float]:
    count = metrics.registry.get_sample_value(f"{name}_count", LABELS)
    total = metrics.registry.get_sample_value(f"{name}_sum", LABELS)
    assert count is not None and total is not None
    return count, total


def test_step_captures_and_clears_batch_scheduled_at(model, monkeypatch):
    clock = install_fake_clock(monkeypatch, start=10.0)
    eng = make_engine(model).engine
    assert eng.last_batch_scheduled_at is None

    # 沒有可排程的 sequence 時保持清空
    assert eng.step() == []
    assert not eng.last_step_ran
    assert eng.last_batch == []
    assert eng.last_batch_scheduled_at is None

    seen_during_forward: list[float | None] = []
    orig_forward = eng.model.forward

    def timed_forward(batch, cache_view):
        seen_during_forward.append(eng.last_batch_scheduled_at)
        out = orig_forward(batch, cache_view)
        clock.advance(0.050)
        return out

    monkeypatch.setattr(eng.model, "forward", timed_forward)

    eng.add_request([1, 2, 3], SamplingParams(temperature=0, max_tokens=1, ignore_eos=True))
    clock.advance(0.005)
    finished = eng.step()
    assert len(finished) == 1
    assert seen_during_forward == [pytest.approx(10.005)]
    assert eng.last_batch_scheduled_at == pytest.approx(10.005)
    assert clock.now == pytest.approx(10.055)

    # 下一步沒有 batch 時清除上次排程時間
    assert eng.step() == []
    assert not eng.last_step_ran
    assert eng.last_batch == []
    assert eng.last_batch_scheduled_at is None


def test_single_token_queue_fixed_as_forward_changes(model, monkeypatch):
    async def run_once(forward_s: float) -> tuple[Metrics, async_engine_mod.RequestTimes]:
        clock = install_fake_clock(monkeypatch, start=100.0)
        ae = make_engine(model)
        ae._loop = asyncio.get_running_loop()
        orig_forward = ae.engine.model.forward

        def timed_forward(batch, cache_view):
            out = orig_forward(batch, cache_view)
            clock.advance(forward_s)
            return out

        monkeypatch.setattr(ae.engine.model, "forward", timed_forward)
        params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
        stream = ae.submit([1, 2, 3], params)
        clock.advance(0.005)
        ae.start()
        try:
            tokens, last = await collect(stream)
        finally:
            ae.stop()
        assert len(tokens) == 1 and last is not None and last.finish_reason == "length"
        metrics = Metrics("tiny", max_model_len=256)
        metrics.observe_request(
            stream.times,
            last.finish_reason,
            last.num_prompt_tokens,
            last.num_output_tokens,
            params.max_tokens,
        )
        ae.engine.cache.check_idle()
        return metrics, stream.times

    async def main():
        return await run_once(0.050), await run_once(0.100)

    (m50, t50), (m100, t100) = asyncio.run(main())

    # forward 從 50ms 變成 100ms，queue 維持 5ms，TTFT 與 inference 反映計算時間
    assert t50.first_scheduled is not None and t100.first_scheduled is not None
    assert t50.first_scheduled - t50.arrival == pytest.approx(0.005)
    assert t100.first_scheduled - t100.arrival == pytest.approx(0.005)

    assert hist_stats(m50, "vllm:request_queue_time_seconds") == (1.0, pytest.approx(0.005))
    assert hist_stats(m100, "vllm:request_queue_time_seconds") == (1.0, pytest.approx(0.005))
    assert hist_stats(m50, "vllm:time_to_first_token_seconds") == (1.0, pytest.approx(0.055))
    assert hist_stats(m100, "vllm:time_to_first_token_seconds") == (1.0, pytest.approx(0.105))
    assert hist_stats(m50, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.050))
    assert hist_stats(m100, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.100))
    assert hist_stats(m50, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.055))
    assert hist_stats(m100, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.105))
    assert hist_stats(m50, "vllm:inter_token_latency_seconds") == (0.0, 0.0)


def test_multi_token_keeps_first_scheduled_across_decode_steps(model, monkeypatch):
    clock = install_fake_clock(monkeypatch, start=20.0)

    async def main():
        ae = make_engine(model)
        ae._loop = asyncio.get_running_loop()
        orig_forward = ae.engine.model.forward

        def timed_forward(batch, cache_view):
            out = orig_forward(batch, cache_view)
            clock.advance(0.060 if batch.is_prefill else 0.015)
            return out

        monkeypatch.setattr(ae.engine.model, "forward", timed_forward)
        params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
        stream = ae.submit([1, 2, 3], params)
        clock.advance(0.005)
        ae.start()
        try:
            tokens, last = await collect(stream)
        finally:
            ae.stop()
        ae.engine.cache.check_idle()
        return tokens, last, stream.times

    tokens, last, times = asyncio.run(main())
    assert len(tokens) == 3 and last is not None and last.finish_reason == "length"
    assert times.arrival == pytest.approx(20.0)
    assert times.first_scheduled == pytest.approx(20.005)
    assert times.first_token == pytest.approx(20.065)
    assert times.finished == pytest.approx(20.095)
    assert times.token_times == pytest.approx([20.065, 20.080, 20.095])

    metrics = Metrics("tiny", max_model_len=256)
    metrics.observe_request(times, last.finish_reason, last.num_prompt_tokens, 3, 3)
    assert hist_stats(metrics, "vllm:request_queue_time_seconds") == (1.0, pytest.approx(0.005))
    assert hist_stats(metrics, "vllm:time_to_first_token_seconds") == (1.0, pytest.approx(0.065))
    assert hist_stats(metrics, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.090))
    assert hist_stats(metrics, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.095))
    assert hist_stats(metrics, "vllm:inter_token_latency_seconds") == (2.0, pytest.approx(0.030))


def test_mid_stream_cancellation_records_partial_inference(model, monkeypatch):
    clock = install_fake_clock(monkeypatch, start=1.0)

    async def main():
        ae = make_engine(model)
        ae._loop = asyncio.get_running_loop()
        orig_forward = ae.engine.model.forward
        orig_apply = ae._apply_pending
        gate = threading.Event()
        apply_calls = 0

        def timed_forward(batch, cache_view):
            out = orig_forward(batch, cache_view)
            clock.advance(0.050)
            return out

        def gated_apply():
            nonlocal apply_calls
            apply_calls += 1
            if apply_calls == 2:
                # 等主執行緒收到第一個 token 並呼叫 abort 再繼續
                assert gate.wait(timeout=5.0)
                clock.advance(0.012)
            orig_apply()

        monkeypatch.setattr(ae.engine.model, "forward", timed_forward)
        monkeypatch.setattr(ae, "_apply_pending", gated_apply)

        params = SamplingParams(temperature=0, max_tokens=10, ignore_eos=True)
        stream = ae.submit([1, 2, 3], params)
        clock.advance(0.005)
        ae.start()
        got, last = [], None
        try:
            async for u in stream:
                got += u.new_token_ids
                last = u
                if len(got) == 1 and not u.finished:
                    stream.abort()
                    gate.set()
        finally:
            gate.set()
            ae.stop()
        ae.engine.cache.check_idle()
        return got, last, stream.times

    got, last, times = asyncio.run(main())
    assert len(got) == 1 and last is not None and last.finish_reason == "abort"
    assert times.arrival == pytest.approx(1.0)
    assert times.first_scheduled == pytest.approx(1.005)
    assert times.first_token == pytest.approx(1.055)
    assert times.finished == pytest.approx(1.067)

    metrics = Metrics("tiny", max_model_len=256)
    metrics.observe_request(times, last.finish_reason, last.num_prompt_tokens, 1, 10)
    assert hist_stats(metrics, "vllm:request_queue_time_seconds") == (1.0, pytest.approx(0.005))
    assert hist_stats(metrics, "vllm:time_to_first_token_seconds") == (1.0, pytest.approx(0.055))
    assert hist_stats(metrics, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.062))
    assert hist_stats(metrics, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.067))
    assert hist_stats(metrics, "vllm:inter_token_latency_seconds") == (0.0, 0.0)


def test_cancel_before_scheduling_and_zero_timestamps(model, monkeypatch):
    async def run_cancel_at_zero():
        install_fake_clock(monkeypatch, start=0.0)
        ae = make_engine(model)
        ae._loop = asyncio.get_running_loop()
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
        stream = ae.submit([1, 2], params)
        stream.abort()
        ae.start()
        try:
            tokens, last = await collect(stream)
        finally:
            ae.stop()
        ae.engine.cache.check_idle()
        return tokens, last, stream.times

    async def run_completed_at_zero():
        clock = install_fake_clock(monkeypatch, start=0.0)
        ae = make_engine(model)
        ae._loop = asyncio.get_running_loop()
        orig_forward = ae.engine.model.forward

        def timed_forward(batch, cache_view):
            out = orig_forward(batch, cache_view)
            if not batch.is_prefill:
                clock.advance(0.010)
            return out

        monkeypatch.setattr(ae.engine.model, "forward", timed_forward)
        params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
        stream = ae.submit([1, 2], params)
        ae.start()
        try:
            tokens, last = await collect(stream)
        finally:
            ae.stop()
        ae.engine.cache.check_idle()
        return tokens, last, stream.times

    # 排程前就取消且時間戳為 0.0：只記錄 e2e，不記錄 queue / inference / ttft
    tokens, last, times = asyncio.run(run_cancel_at_zero())
    assert tokens == [] and last is not None and last.finish_reason == "abort"
    assert times.arrival == 0.0
    assert times.first_scheduled is None
    assert times.first_token is None
    assert times.finished == 0.0
    m_cancel = Metrics("tiny", max_model_len=256)
    m_cancel.observe_request(times, last.finish_reason, last.num_prompt_tokens, 0, 4)
    assert hist_stats(m_cancel, "vllm:e2e_request_latency_seconds") == (1.0, 0.0)
    assert hist_stats(m_cancel, "vllm:request_queue_time_seconds") == (0.0, 0.0)
    assert hist_stats(m_cancel, "vllm:request_inference_time_seconds") == (0.0, 0.0)
    assert hist_stats(m_cancel, "vllm:time_to_first_token_seconds") == (0.0, 0.0)

    # 0.0 的 first_scheduled 與 first_token 不能被後續 decode 覆寫或當成 falsy
    tokens2, last2, times2 = asyncio.run(run_completed_at_zero())
    assert len(tokens2) == 2 and last2 is not None and last2.finish_reason == "length"
    assert times2.arrival == 0.0
    assert times2.first_scheduled == 0.0
    assert times2.first_token == 0.0
    assert times2.finished == pytest.approx(0.010)
    m_zero = Metrics("tiny", max_model_len=256)
    m_zero.observe_request(times2, last2.finish_reason, last2.num_prompt_tokens, 2, 2)
    assert hist_stats(m_zero, "vllm:request_queue_time_seconds") == (1.0, 0.0)
    assert hist_stats(m_zero, "vllm:time_to_first_token_seconds") == (1.0, 0.0)
    assert hist_stats(m_zero, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.010))
    assert hist_stats(m_zero, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.010))


def test_preemption_and_resume_preserves_first_scheduled(model, monkeypatch):
    clock = install_fake_clock(monkeypatch, start=0.0)

    async def main():
        # 3 個 block（每塊 4 token）讓兩條 3-token prompt 同時 prefill，decode 時必觸發搶占
        ae = make_engine(model, num_kv_blocks=3, block_size=4, max_num_seqs=2, max_model_len=12)
        ae._loop = asyncio.get_running_loop()
        orig_forward = ae.engine.model.forward

        def timed_forward(batch, cache_view):
            out = orig_forward(batch, cache_view)
            clock.advance(0.040 if batch.is_prefill else 0.010)
            return out

        monkeypatch.setattr(ae.engine.model, "forward", timed_forward)
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
        s1 = ae.submit([1, 2, 3], params)
        s2 = ae.submit([4, 5, 6], params)
        clock.advance(0.005)
        ae.start()
        try:
            (tok1, last1), (tok2, last2) = await asyncio.gather(collect(s1), collect(s2))
        finally:
            ae.stop()
        ae.engine.cache.check_idle()
        return ae, s1, s2, tok1, last1, tok2, last2

    ae, s1, s2, tok1, last1, tok2, last2 = asyncio.run(main())
    assert len(tok1) == 4 and last1 is not None and last1.finish_reason == "length"
    assert len(tok2) == 4 and last2 is not None and last2.finish_reason == "length"
    assert s2.seq.num_preemptions == 1
    assert ae.engine.scheduler.num_preemptions == 1

    # s2 被搶占後重新 prefill，first_scheduled 仍維持第一次入選的時間 0.005
    assert s1.times.first_scheduled == pytest.approx(0.005)
    assert s2.times.first_scheduled == pytest.approx(0.005)
    assert s2.times.first_token == pytest.approx(0.045)
    assert s1.times.finished == pytest.approx(0.075)
    assert s2.times.finished == pytest.approx(0.125)

    metrics = Metrics("tiny", max_model_len=12)
    metrics.observe_request(s2.times, last2.finish_reason, last2.num_prompt_tokens, 4, 4)
    assert hist_stats(metrics, "vllm:request_queue_time_seconds") == (1.0, pytest.approx(0.005))
    assert hist_stats(metrics, "vllm:time_to_first_token_seconds") == (1.0, pytest.approx(0.045))
    assert hist_stats(metrics, "vllm:request_inference_time_seconds") == (1.0, pytest.approx(0.120))
    assert hist_stats(metrics, "vllm:e2e_request_latency_seconds") == (1.0, pytest.approx(0.125))
