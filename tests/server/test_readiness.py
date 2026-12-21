"""M3.5-D1 readiness：連續推理失敗門檻、恢復與 GET /health 行為。"""

from __future__ import annotations

import asyncio
import threading

import pytest

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.server.async_engine import (
    UNHEALTHY_CONSECUTIVE_STEP_FAILURES,
    AsyncEngine,
    EngineOverloaded,
)

TIMEOUT = 5.0
GREEDY = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)


def _make_engine(model, *, max_queued: int = 16, max_num_seqs: int = 4) -> AsyncEngine:
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=128,
            block_size=8,
            scheduler=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=256,
                max_model_len=256,
            ),
        ),
    )
    return AsyncEngine(eng, max_queued=max_queued)


async def _next_update(stream):
    return await asyncio.wait_for(stream.__anext__(), timeout=TIMEOUT)


async def _collect(stream):
    tokens: list[int] = []
    last = None
    while True:
        try:
            u = await _next_update(stream)
        except StopAsyncIteration:
            break
        tokens.extend(u.new_token_ids)
        last = u
    assert last is not None
    return tokens, last


def test_health_endpoint_readiness_transitions_and_recovery(client, monkeypatch):
    """經由真實 GET /health 驗證 1、2 次失敗仍為 200，3 次以上轉 503，成功後恢復 200。"""
    assert UNHEALTHY_CONSECUTIVE_STEP_FAILURES == 3

    model = client.server.engine.engine.model
    orig_forward = model.forward
    should_fail = True

    def fake_forward(*args, **kwargs):
        if should_fail:
            raise RuntimeError("forward failed")
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", fake_forward)
    payload = {"model": "tiny", "prompt": [1, 2], "temperature": 0, "max_tokens": 1}

    r0 = client.get("/health")
    assert r0.status_code == 200 and r0.content == b""

    # 第 1、2 次連續失敗仍維持 200
    for _ in range(2):
        resp = client.post("/v1/completions", json=payload)
        assert resp.status_code == 500
        health = client.get("/health")
        assert health.status_code == 200 and health.content == b""

    # 第 3、4 次連續失敗轉為 503，但 engine thread 仍存活且持續服務
    for _ in range(2):
        resp = client.post("/v1/completions", json=payload)
        assert resp.status_code == 500
        health = client.get("/health")
        assert health.status_code == 503 and health.content == b""
        assert client.server.engine.error is None
        assert client.server.engine._thread is not None
        assert client.server.engine._thread.is_alive()

    # 後續成功 step 重設連續失敗計數，/health 立即恢復 200
    should_fail = False
    ok = client.post("/v1/completions", json=payload)
    assert ok.status_code == 200
    recovered = client.get("/health")
    assert recovered.status_code == 200 and recovered.content == b""


def test_readiness_updates_before_dispatch(tiny_model, monkeypatch):
    """readiness 狀態必須在 _dispatch 送出 StepUpdate 之前就已更新。"""
    ae = _make_engine(tiny_model)
    orig_forward = tiny_model.forward
    should_fail = True

    def fake_forward(*args, **kwargs):
        if should_fail:
            raise RuntimeError("forward failed")
        return orig_forward(*args, **kwargs)

    observed: list[tuple[str | None, bool]] = []
    orig_send = ae._send

    def track_send(stream, update):
        observed.append((update.finish_reason, ae.healthy))
        orig_send(stream, update)

    monkeypatch.setattr(tiny_model, "forward", fake_forward)
    monkeypatch.setattr(ae, "_send", track_send)

    async def main():
        nonlocal should_fail
        ae.start()
        try:
            for _ in range(3):
                _, last = await _collect(ae.submit([1, 2], GREEDY))
                assert last.finish_reason == "error"
            should_fail = False
            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "length"
        finally:
            ae.stop()

    asyncio.run(main())
    assert observed == [("error", True), ("error", True), ("error", False), ("length", True)]
    ae.engine.cache.check_idle()


def test_multi_request_failed_batch_counts_once(tiny_model, monkeypatch):
    """同一個 batch 內有多個 request 失敗時，只算一次連續失敗。"""
    ae = _make_engine(tiny_model, max_num_seqs=4)
    batch_sizes: list[int] = []

    def fail_forward(batch, cache_view):
        batch_sizes.append(len(batch.seqs))
        raise RuntimeError("batch boom")

    monkeypatch.setattr(tiny_model, "forward", fail_forward)

    async def main():
        # 在 start() 前一次送進 3 個 request，確保由同一個 batch 排程
        streams = [ae.submit([1, 2], GREEDY) for _ in range(3)]
        ae.start()
        try:
            results = await asyncio.gather(*(_collect(s) for s in streams))
            assert all(last.finish_reason == "error" for _, last in results)
            assert batch_sizes == [3]
            assert ae.healthy

            # 第 2 次失敗 batch 仍維持 healthy
            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error"
            assert ae.healthy

            # 第 3 次失敗 batch 才轉為 unhealthy
            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error"
            assert not ae.healthy
        finally:
            ae.stop()

    asyncio.run(main())
    ae.engine.cache.check_idle()


def test_success_resets_streak_before_threshold_including_non_final_decode(tiny_model, monkeypatch):
    """尚未結束的中繼 decode step 成功時，也必須把連續失敗次數歸零。"""
    ae = _make_engine(tiny_model)
    orig_forward = tiny_model.forward
    mode = "fail"
    allow_step2 = threading.Event()

    def scripted_forward(batch, cache_view):
        nonlocal mode
        if mode == "fail":
            raise RuntimeError("step boom")
        if mode == "succeed_once_then_gate_fail":
            mode = "gate_fail"
            return orig_forward(batch, cache_view)
        if mode == "gate_fail":
            assert allow_step2.wait(TIMEOUT)
            mode = "fail"
            raise RuntimeError("step 2 boom")
        return orig_forward(batch, cache_view)

    monkeypatch.setattr(tiny_model, "forward", scripted_forward)

    async def main():
        nonlocal mode
        ae.start()
        try:
            for _ in range(2):
                _, last = await _collect(ae.submit([1, 2], GREEDY))
                assert last.finish_reason == "error"
            assert ae.healthy

            # 多 token 請求的第 1 步成功（非最終輸出），應將 streak 歸零
            mode = "succeed_once_then_gate_fail"
            s = ae.submit([1, 2], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))
            u1 = await _next_update(s)
            assert not u1.finished and len(u1.new_token_ids) == 1
            assert ae.healthy

            # 放行第 2 步使其失敗：若第 1 步沒歸零這裡會達 3 次而變 unhealthy
            allow_step2.set()
            u2 = await _next_update(s)
            assert u2.finished and u2.finish_reason == "error"
            assert ae.healthy

            # 再失敗 1 次（累計 2 次）仍為 healthy，第 3 次才變 unhealthy
            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error"
            assert ae.healthy

            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error"
            assert not ae.healthy
        finally:
            allow_step2.set()
            ae.stop()

    asyncio.run(main())
    ae.engine.cache.check_idle()


def test_idle_empty_step_validation_overload_and_abort_do_not_mask_failures(
    tiny_model, monkeypatch
):
    """閒置、空 step、驗證錯誤、過載與 step 外取消既不累計失敗，也不重設失敗次數。"""
    ae = _make_engine(tiny_model, max_queued=1, max_num_seqs=1)

    def fail_forward(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(tiny_model, "forward", fail_forward)

    return_empty = False
    empty_step_ran = threading.Event()
    orig_schedule = ae.engine.scheduler.schedule

    def wrapped_schedule():
        if return_empty:
            empty_step_ran.set()
            return None
        return orig_schedule()

    monkeypatch.setattr(ae.engine.scheduler, "schedule", wrapped_schedule)

    entered_idle = threading.Event()
    orig_wait = ae._wake.wait

    def track_wait(timeout=None):
        entered_idle.set()
        return orig_wait(timeout)

    monkeypatch.setattr(ae._wake, "wait", track_wait)

    async def main():
        nonlocal return_empty
        ae.start()
        try:
            # 先累計 2 次失敗
            for _ in range(2):
                _, last = await _collect(ae.submit([1, 2], GREEDY))
                assert last.finish_reason == "error"
            assert ae.healthy

            # 驗證錯誤：不計入也不重設
            with pytest.raises(ValueError):
                ae.submit([10**6], GREEDY)
            assert ae.healthy

            # 空 step + 過載 + step 外取消 + 閒置：都不計入也不重設
            return_empty = True
            s_abort = ae.submit([1, 2], GREEDY)
            assert empty_step_ran.wait(TIMEOUT)
            with pytest.raises(EngineOverloaded):
                ae.submit([1, 2], GREEDY)
            assert ae.healthy

            entered_idle.clear()
            s_abort.abort()
            _, last = await _collect(s_abort)
            assert last.finish_reason == "abort"
            assert entered_idle.wait(TIMEOUT)
            assert ae.healthy

            # 第 3 次失敗立即轉為 unhealthy，代表前述事件都沒有把 streak 清零
            return_empty = False
            _, last = await _collect(ae.submit([1, 2], GREEDY))
            assert last.finish_reason == "error"
            assert not ae.healthy

            # unhealthy 狀態下閒置或驗證錯誤也不會誤恢復
            entered_idle.clear()
            ae._wake.set()
            assert entered_idle.wait(TIMEOUT)
            assert not ae.healthy
            with pytest.raises(ValueError):
                ae.submit([10**6], GREEDY)
            assert not ae.healthy
        finally:
            ae.stop()

    asyncio.run(main())
    ae.engine.cache.check_idle()
