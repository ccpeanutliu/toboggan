"""M5-Muse-J. Offline ASGI checks, no external server or release weights.

Scripted UTF-8 token streams cover the wire format. The tiny Muse engine runs
the lifecycle tests with an intentionally minimal one-token prompt template.
"""

import asyncio
import copy
import json
import threading

import httpx
import pytest

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from engine.server.app import Server, ServerConfig, build_app
from engine.server.async_engine import AsyncEngine
from tests.server.test_api_parsers import TOOLS, events, scripted_client
from tests.support.tiny import build_tiny_muse

CHAT = "/v1/chat/completions"
USER = {"role": "user", "content": "台北天氣？"}
PRIVATE = " to=self<|message|>never-publish<|eom|><|start|>assistant"
ANSWER = " to=user<|message|>台北有雨🌧️"
TOOL = (
    ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">台北</atem:parameter>\n'
    '<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
)


@pytest.fixture
def tok(tiny_tok):
    # Preserve UTF-8 byte decoding and register actual *special* markers. If
    # the API drops specials, parsing the scripted response must fail.
    tok = copy.deepcopy(tiny_tok)
    tok.hf.backend_tokenizer.add_special_tokens(
        ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"]
    )
    tok.hf.eos_token = "<|end_of_text|>"
    tok.hf.chat_template = """{%- if enable_thinking is defined -%}{{ raise_exception('Qwen option') }}{%- endif -%}{{ 'z' }}"""
    assert tok.encode("<|eom|>", add_special_tokens=False) == [
        tok.hf.convert_tokens_to_ids("<|eom|>")
    ]
    return tok


def _script(tok, text, reason="stop"):
    return scripted_client(
        tok, "tiny-muse", text, reason, muse=True, tool_parser="muse", reasoning_parser=None
    )


def _both(client, **kwargs):
    body = {"messages": [USER], "reasoning_effort": "low", **kwargs}
    full = client.post(CHAT, json=body)
    sse = client.post(
        CHAT, json={**body, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert full.status_code == sse.status_code == 200
    assert "never-publish" not in full.text + sse.text
    frames = events(sse)
    assert frames[-1] == "[DONE]" and frames[-2]["choices"] == []
    response = full.json()
    assert frames[-2]["usage"] == {k: v for k, v in response["usage"].items() if v is not None}
    assert response["usage"]["total_tokens"] == 1 + response["usage"]["completion_tokens"]
    choice = response["choices"][0]
    assert frames[-3]["choices"][0]["finish_reason"] == choice["finish_reason"]
    deltas = [chunk["choices"][0]["delta"] for chunk in frames[:-2]]
    assert not any(d.get("reasoning") for d in deltas)
    assert not choice["message"].get("reasoning")
    assert "".join(d.get("content", "") for d in deltas) == (choice["message"]["content"] or "")
    return choice, [tc for d in deltas for tc in d.get("tool_calls", [])]


def test_private_and_unicode_stream_roundtrip(tok):
    client, engine = _script(tok, PRIVATE + ANSWER)
    with client:
        choice, calls = _both(client)
    assert not calls and choice["message"]["content"] == "台北有雨🌧️"
    assert engine.last_stream.seq.prompt_ids == tok.encode("z", add_special_tokens=False)


def test_tool_call_roundtrip_into_next_request(tok):
    client, _ = _script(tok, PRIVATE + TOOL)
    with client:
        choice, calls = _both(client, tools=TOOLS)
        assert choice["finish_reason"] == "tool_calls"
        [call] = choice["message"]["tool_calls"]
        assert len(calls) == 1 and calls[0]["function"] == call["function"]
        assert call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "台北", "days": 3}
        result = {"role": "tool", "tool_call_id": call["id"], "content": "rain"}
        reply = client.post(
            CHAT, json={"messages": [USER, choice["message"], result], "tools": TOOLS}
        )
        assert reply.status_code == 200, reply.text


@pytest.mark.parametrize(
    "text,reason",
    [
        (TOOL, "length"),
        (TOOL.replace(">3<", ">bad<"), "stop"),
        (" to=unknown<|message|>never-publish", "stop"),
        (" to=self<|message|>never-publish", "length"),
    ],
)
def test_invalid_or_partial_calls_do_not_leak_or_execute(tok, text, reason):
    client, _ = _script(tok, text, reason)
    with client:
        choice, calls = _both(client, tools=TOOLS)
    assert not calls and not choice["message"].get("tool_calls")
    assert not choice["message"]["content"]


@pytest.mark.parametrize(
    "fields,status",
    [
        ({"model": "missing"}, 404),
        ({"reasoning_effort": "off"}, 400),
        ({"chat_template_kwargs": {"enable_thinking": True}}, 400),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]},
            400,
        ),
        (
            {
                "messages": [
                    USER,
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "x",
                                "function": {"name": "f", "arguments": "{"},
                            }
                        ],
                    },
                    {"role": "tool", "content": "result", "tool_call_id": "x"},
                ]
            },
            400,
        ),
    ],
)
def test_invalid_requests_fail_before_submission(tok, fields, status):
    client, engine = _script(tok, ANSWER)
    with client:
        reply = client.post(CHAT, json={"messages": [USER], **fields})
    assert reply.status_code == status and reply.json()["error"]["code"] == status
    assert not hasattr(engine, "last_stream")


@pytest.fixture
def server(tok, tmp_path):
    build_tiny_muse().save_pretrained(tmp_path)
    model = MuseForCausalLM(load_muse(tmp_path))
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=64,
            block_size=16,
            scheduler=SchedulerConfig(max_num_seqs=4, max_model_len=256),
        ),
    )
    config = ServerConfig(
        served_names=["muse-tiny"],
        model_root="tiny",
        max_model_len=256,
        muse=True,
        tool_parser="muse",
    )
    live = Server(config, AsyncEngine(engine), tok)
    yield live
    assert live.engine.num_unfinished() == 0
    engine.cache.check_idle()


def test_concurrent_completions_match_greedy_and_end_idle(server):
    app = build_app(server)
    prompts = [[1, 27], [1, 27, 2, 36, 16], [1, 32, 45]]
    expected = [
        server.tok.decode(
            greedy(server.engine.engine.model, ids, 8, stop_at_eos=False), skip_special_tokens=True
        ).rstrip("\ufffd")
        for ids in prompts
    ]

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            models = await client.get("/v1/models")
            assert models.json()["data"][0]["id"] == "muse-tiny"
            assert (await client.get("/health")).status_code == 200
            responses = await asyncio.gather(
                *[
                    client.post(
                        "/v1/completions",
                        json={"prompt": ids, "temperature": 0, "ignore_eos": True, "max_tokens": 8},
                    )
                    for ids in prompts
                ]
            )
            for reply, answer in zip(responses, expected, strict=True):
                assert reply.status_code == 200, reply.text
                assert reply.json()["choices"][0]["text"] == answer
                assert reply.json()["usage"]["completion_tokens"] == 8
            assert (await client.get("/health")).status_code == 200

    asyncio.run(asyncio.wait_for(run(), timeout=10))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api_key", [None, "test-secret"])
def test_timeout_or_stream_disconnect_releases_muse_cache(server, monkeypatch, stream, api_key):
    # A real first step allocates the ring and page. Hold the engine there while
    # ASGI receives a disconnect (SSE) or the client deadline cancels its task.
    app = build_app(server, api_key=api_key)
    engine = server.engine.engine
    step = engine.step
    entered = threading.Event()
    release = threading.Event()

    def gated_step():
        result = step()
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(engine, "step", gated_step)

    async def run():
        body = json.dumps(
            {"messages": [USER], "max_tokens": 100, "ignore_eos": True, "stream": stream}
        ).encode()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "scheme": "http",
            "method": "POST",
            "path": CHAT,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        if api_key:
            scope["headers"].append((b"authorization", f"Bearer {api_key}".encode()))
        sent = False
        disconnect = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                assert message["status"] == 200

        async with app.router.lifespan_context(app):
            request = asyncio.create_task(app(scope, receive, send))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                assert engine.cache.num_free_slots == 3
                if stream:
                    disconnect.set()
                    await asyncio.wait_for(request, 2)
                else:
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(request, 0.01)
            finally:
                release.set()
            for _ in range(200):
                if not server.engine.num_unfinished():
                    break
                await asyncio.sleep(0.01)
            assert server.engine.num_unfinished() == 0 and server.engine.healthy
            assert server.metrics.success["abort"]._value.get() == 1
            engine.cache.check_idle()

    asyncio.run(asyncio.wait_for(run(), timeout=10))
