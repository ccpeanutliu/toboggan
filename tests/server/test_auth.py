"""啟用 API key 後，只有 GET /health 免驗證。"""

import pytest
from fastapi.testclient import TestClient

from engine.server.app import build_app
from tests.server.test_api import MSG, sse

AUTH = {"Authorization": "Bearer test-secret"}


@pytest.fixture
def secured(server_factory):
    server = server_factory()
    with TestClient(build_app(server, api_key="test-secret")) as client:
        yield client
    server.engine.engine.cache.check_idle()


def assert_unauthorized(response):
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["code"] == 401 and error["param"] is None
    assert error["message"] and error["type"]
    for secret in ("test-secret", "wrong-secret"):
        assert secret not in response.text and secret not in str(response.headers)


def test_only_get_health_is_public(secured):
    assert secured.get("/health").status_code == 200
    assert_unauthorized(secured.post("/health"))
    for path in ("/v1/models", "/metrics", "/unknown"):
        assert_unauthorized(secured.get(path))
    models = secured.get("/v1/models", headers=AUTH)
    assert models.status_code == 200 and models.json()["data"][0]["id"] == "tiny"
    metrics = secured.get("/metrics", headers=AUTH)
    assert metrics.status_code == 200 and "vllm:num_requests_running" in metrics.text


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_auth_precedes_json_parsing(secured, path):
    def malformed(headers):
        return secured.post(
            path, content=b"{", headers=[("Content-Type", "application/json"), *headers]
        )

    good = ("Authorization", "Bearer test-secret")
    wrong = ("authorization", "Bearer wrong-secret")
    for headers in (
        [],
        [wrong],
        [("Authorization", "Basic test-secret")],
        [good, good],
        [good, wrong],
        [wrong, good],
    ):
        assert_unauthorized(malformed(headers))
    assert malformed([good]).status_code == 400


@pytest.mark.parametrize(
    ("path", "body"),
    [("/v1/chat/completions", {"messages": MSG}), ("/v1/completions", {"prompt": "Hi"})],
)
def test_authenticated_generation_and_streaming(secured, path, body):
    payload = {**body, "temperature": 0, "max_tokens": 2, "ignore_eos": True}
    response = secured.post(path, json=payload, headers=AUTH)
    assert response.status_code == 200 and response.json()["usage"]["completion_tokens"] == 2
    with secured.stream("POST", path, json={**payload, "stream": True}, headers=AUTH) as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        events = sse(stream)
    assert events[-1] == "[DONE]" and events[-2]["choices"][0]["finish_reason"] == "length"


def test_bearer_header_is_the_only_credential_source(secured):
    assert secured.get("/v1/models", headers={"authorization": "bEaReR  test-secret"}).is_success
    assert_unauthorized(secured.get("/v1/models?api_key=test-secret"))
    assert_unauthorized(secured.get("/v1/models", headers={"x-api-key": "test-secret"}))
    for value in ("Bearer", "Bearer TEST-SECRET", "Bearer test-secret, Bearer test-secret"):
        assert_unauthorized(secured.get("/v1/models", headers={"Authorization": value}))


def test_unauthorized_request_never_reads_body_or_reaches_app():
    import asyncio

    from engine.server.auth import BearerAuth, key_digest

    async def unexpected(*args):
        pytest.fail("request passed authentication boundary")

    messages = []

    async def send(message):
        messages.append(message)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}
    app = BearerAuth(unexpected, digest=key_digest("test-secret"))
    asyncio.run(app(scope, unexpected, send))
    assert messages[0]["status"] == 401


def test_cli_key_reaches_live_http_server(tiny_qwen3_8, tmp_path):
    """Use a real loopback socket so an omitted CLI → app handoff cannot silently pass."""
    import os
    import secrets
    import subprocess
    import sys
    import time

    import httpx

    from tests.conftest import free_port

    key = secrets.token_urlsafe(32)
    port = free_port()
    log = tmp_path / "server.log"
    cmd = [
        sys.executable, "-m", "engine.server", "--model", str(tiny_qwen3_8),
        "--port", str(port), "--served-model-name", "tiny", "--max-model-len", "256",
        "--num-gpu-blocks-override", "64", "--max-num-seqs", "1",
    ]  # fmt: skip
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", TOBOGGAN_API_KEY=key, TOBOGGAN_PROFILE="default"
    )
    with (
        log.open("w") as output,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10) as client,
    ):
        proc = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.1)
            else:
                pytest.fail("loopback server did not start")
            assert_unauthorized(client.get("/v1/models"))
            assert_unauthorized(client.get("/v1/models?api_key=invalid-query-key"))
            headers = {"Authorization": f"Bearer {key}"}
            assert client.get("/v1/models", headers=headers).json()["data"][0]["id"] == "tiny"
            payload = {"model": "tiny", "messages": MSG, "max_tokens": 2, "stream": True}
            with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as r:
                assert r.status_code == 200
                assert sse(r)[-1] == "[DONE]"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    assert key not in log.read_text()
    assert "invalid-query-key" not in log.read_text()
