"""client 斷線：一個 engine step 內釋放 cache（計畫第 10 節）。用真的 uvicorn 與 socket。"""

from __future__ import annotations

import threading
import time

import httpx
import pytest
import uvicorn

from engine.server.app import build_app


@pytest.fixture
def live(server_factory):
    server = server_factory()
    config = uvicorn.Config(build_app(server), host="127.0.0.1", port=0, log_level="warning")
    uv = uvicorn.Server(config)
    t = threading.Thread(target=uv.run, daemon=True)
    t.start()
    deadline = time.time() + 30
    while not uv.started:
        assert time.time() < deadline, "uvicorn 沒有啟動"
        time.sleep(0.05)
    port = uv.servers[0].sockets[0].getsockname()[1]
    yield server, f"http://127.0.0.1:{port}"
    uv.should_exit = True
    t.join(10)


def wait_idle(server, timeout=5.0):
    eng = server.engine
    deadline = time.time() + timeout
    while time.time() < deadline:
        if eng.num_unfinished() == 0:
            eng.engine.cache.check_idle()
            return
        time.sleep(0.02)
    raise AssertionError(f"{eng.num_unfinished()} 個 request 沒有結束")


LONG = {
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 200,
    "ignore_eos": True,
    "temperature": 0,
}


def test_stream_disconnect_frees_the_cache(live):
    server, url = live
    with (
        httpx.Client(timeout=30) as c,
        c.stream("POST", f"{url}/v1/chat/completions", json={**LONG, "stream": True}) as r,
    ):
        lines = r.iter_lines()
        for _ in range(4):
            next(lines)
    # 關掉連線之後
    wait_idle(server)
    assert server.metrics.success["abort"]._value.get() == 1


def test_non_stream_disconnect_frees_the_cache(live):
    server, url = live
    # tiny 模型 240 個 token 在閒置的 CPU 上約 0.3 秒就跑完，會趕在 client 逾時之前；每步加一點延遲，
    # 確保 client 斷線時 request 一定還在跑
    step = server.engine.engine.step

    def slow_step():
        time.sleep(0.01)
        return step()

    server.engine.engine.step = slow_step
    with pytest.raises(httpx.ReadTimeout), httpx.Client(timeout=0.3) as c:
        c.post(f"{url}/v1/chat/completions", json={**LONG, "max_tokens": 240})
    wait_idle(server)
    assert server.metrics.success["abort"]._value.get() == 1
