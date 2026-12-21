"""輸入 tokenization 移出 asyncio 事件迴圈的測試（M3.5-D2）。"""

from __future__ import annotations

import asyncio
import contextlib
import threading

import httpx
import pytest

from engine.server.app import build_app

_TIMEOUT = 5.0


def test_chat_tokenize_does_not_block_event_loop(server_factory, monkeypatch):
    """chat template 與 tokenize 在背景執行緒執行，阻塞時 /health 仍可立即回應。"""
    server = server_factory()
    assert server.output_hf is not server.tok.hf
    app = build_app(server)
    orig = server.tok.apply_chat_template

    async def _run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def slow_apply(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=_TIMEOUT), "chat tokenize gate 等待逾時"
            return orig(*args, **kwargs)

        monkeypatch.setattr(server.tok, "apply_chat_template", slow_apply)
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            req_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                    },
                )
            )
            try:
                await asyncio.wait_for(entered.wait(), timeout=_TIMEOUT)
                health = await asyncio.wait_for(client.get("/health"), timeout=_TIMEOUT)
                assert health.status_code == 200
                assert not req_task.done()
                release.set()
                resp = await asyncio.wait_for(req_task, timeout=_TIMEOUT)
            finally:
                release.set()
                if not req_task.done():
                    req_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await req_task
            assert resp.status_code == 200
            assert resp.json()["object"] == "chat.completion"

    asyncio.run(_run())
    server.engine.engine.cache.check_idle()


@pytest.mark.parametrize("prompt", ["hello", ["hello"]])
def test_completion_tokenize_off_loop_and_token_ids_bypass(server_factory, monkeypatch, prompt):
    """文字 prompt（含單元素 list）不阻塞事件迴圈，且 token ID prompt 直接略過 tokenizer。"""
    server = server_factory()
    app = build_app(server)
    orig = server.tok.encode
    token_ids = orig("hi")
    encode_calls = 0

    async def _run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def slow_encode(*args, **kwargs):
            nonlocal encode_calls
            encode_calls += 1
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=_TIMEOUT), "completion encode gate 等待逾時"
            return orig(*args, **kwargs)

        monkeypatch.setattr(server.tok, "encode", slow_encode)
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            req_task = asyncio.create_task(
                client.post(
                    "/v1/completions",
                    json={"model": "tiny", "prompt": prompt, "max_tokens": 4},
                )
            )
            try:
                await asyncio.wait_for(entered.wait(), timeout=_TIMEOUT)
                health = await asyncio.wait_for(client.get("/health"), timeout=_TIMEOUT)
                assert health.status_code == 200
                bypass = await asyncio.wait_for(
                    client.post(
                        "/v1/completions",
                        json={"model": "tiny", "prompt": token_ids, "max_tokens": 4},
                    ),
                    timeout=_TIMEOUT,
                )
                assert bypass.status_code == 200
                assert bypass.json()["object"] == "text_completion"
                assert encode_calls == 1
                assert not req_task.done()
                release.set()
                resp = await asyncio.wait_for(req_task, timeout=_TIMEOUT)
            finally:
                release.set()
                if not req_task.done():
                    req_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await req_task
            assert resp.status_code == 200
            assert resp.json()["object"] == "text_completion"

    asyncio.run(_run())
    server.engine.engine.cache.check_idle()


def test_overlapping_tokenize_serialized_and_cancelled_caller_isolated(server_factory, monkeypatch):
    """重疊輸入 tokenize 必須序列化；取消執行中的請求不會送進 engine，也不會提前放鎖。"""
    server = server_factory()
    app = build_app(server)
    orig_encode = server.tok.encode
    orig_submit = server.submit
    state_lock = threading.Lock()
    active = 0
    max_active = 0
    call_count = 0
    submit_count = 0

    def counting_submit(*args, **kwargs):
        nonlocal submit_count
        submit_count += 1
        return orig_submit(*args, **kwargs)

    monkeypatch.setattr(server, "submit", counting_submit)

    async def _run():
        loop = asyncio.get_running_loop()
        entered = [asyncio.Event(), asyncio.Event()]
        gates = [threading.Event(), threading.Event()]

        def gated_encode(*args, **kwargs):
            nonlocal active, max_active, call_count
            with state_lock:
                idx = call_count
                call_count += 1
                active += 1
                max_active = max(max_active, active)
            try:
                loop.call_soon_threadsafe(entered[idx].set)
                assert gates[idx].wait(timeout=_TIMEOUT), f"encode gate {idx} 等待逾時"
                return orig_encode(*args, **kwargs)
            finally:
                with state_lock:
                    active -= 1

        monkeypatch.setattr(server.tok, "encode", gated_encode)
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            task1 = asyncio.create_task(
                client.post(
                    "/v1/completions",
                    json={"model": "tiny", "prompt": "first", "max_tokens": 4},
                )
            )
            task2 = None
            try:
                await asyncio.wait_for(entered[0].wait(), timeout=_TIMEOUT)
                task2 = asyncio.create_task(
                    client.post(
                        "/v1/completions",
                        json={"model": "tiny", "prompt": "second", "max_tokens": 4},
                    )
                )
                task1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task1, timeout=_TIMEOUT)
                # 第一個 worker 仍在執行，事件迴圈保持暢通，第二個請求必須等它結束才可進入
                health = await asyncio.wait_for(client.get("/health"), timeout=_TIMEOUT)
                assert health.status_code == 200
                assert not entered[1].is_set()
                assert call_count == 1
                gates[0].set()
                await asyncio.wait_for(entered[1].wait(), timeout=_TIMEOUT)
                gates[1].set()
                resp2 = await asyncio.wait_for(task2, timeout=_TIMEOUT)
                assert resp2.status_code == 200
            finally:
                for g in gates:
                    g.set()
                for t in (task1, task2):
                    if t is not None and not t.done():
                        t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await t

    asyncio.run(_run())
    assert max_active == 1
    assert call_count == 2
    assert submit_count == 1
    server.engine.engine.cache.check_idle()


def test_chat_template_error_returns_400_and_releases_lock(server_factory, monkeypatch):
    """chat template 在背景執行緒拋錯時仍回 400，且正確釋放鎖讓後續請求正常完成。"""
    server = server_factory()
    app = build_app(server)
    orig = server.tok.apply_chat_template
    fail_next = True

    def flaky_apply(*args, **kwargs):
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("bad template")
        return orig(*args, **kwargs)

    monkeypatch.setattr(server.tok, "apply_chat_template", flaky_apply)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        payload = {
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            bad = await asyncio.wait_for(
                client.post("/v1/chat/completions", json=payload), timeout=_TIMEOUT
            )
            assert bad.status_code == 400
            assert "Chat template error: bad template" in bad.text
            ok = await asyncio.wait_for(
                client.post("/v1/chat/completions", json=payload), timeout=_TIMEOUT
            )
            assert ok.status_code == 200

    asyncio.run(_run())
    server.engine.engine.cache.check_idle()
