"""HTTP API：欄位、錯誤格式、串流 chunk、取消。用 tiny 模型（隨機權重，輸出是亂碼，但 greedy 可重現）。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from engine.core.greedy import greedy
from engine.server.app import build_app

MSG = [{"role": "user", "content": "What's the weather in Taipei?"}]


def sse(resp) -> list:
    events = []
    for line in resp.iter_lines():
        if not line:
            continue
        assert line.startswith("data: "), line
        data = line[len("data: ") :]
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


def chat(client, **body):
    return client.post("/v1/chat/completions", json={"messages": MSG, **body})


def test_models_and_health(client):
    r = client.get("/v1/models").json()
    assert [m["id"] for m in r["data"]] == ["tiny", "tiny-alias"]
    assert r["data"][0]["max_model_len"] == 256 and r["data"][0]["object"] == "model"
    h = client.get("/health")
    assert h.status_code == 200 and h.content == b""


def test_chat_greedy_matches_the_model(client, tiny_model, tiny_tok):
    r = chat(client, model="tiny-alias", temperature=0, max_tokens=12, ignore_eos=True)
    assert r.status_code == 200, r.text
    body = r.json()
    prompt = tiny_tok.apply_chat_template(MSG, add_generation_prompt=True)
    ids = greedy(tiny_model, prompt, 12, stop_at_eos=False)
    choice = body["choices"][0]
    assert choice["message"]["content"] == tiny_tok.decode(ids, skip_special_tokens=True)
    assert choice["message"]["reasoning"] is None and "tool_calls" not in choice["message"]
    assert choice["finish_reason"] == "length" and choice["stop_reason"] is None
    assert body["model"] == "tiny"  # 永遠是第一個 served name
    assert body["id"].startswith("chatcmpl-") and body["object"] == "chat.completion"
    assert body["usage"] == {
        "prompt_tokens": len(prompt),
        "total_tokens": len(prompt) + 12,
        "completion_tokens": 12,
        "completion_tokens_details": None,
    }
    assert list(choice["message"]) == [
        "role",
        "content",
        "refusal",
        "audio",
        "function_call",
        "reasoning",
    ]


def test_streaming_matches_non_streaming(client):
    full = chat(client, temperature=0, max_tokens=10, ignore_eos=True).json()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": MSG, "temperature": 0, "max_tokens": 10, "ignore_eos": True, "stream": True,
              "stream_options": {"include_usage": True}},
    ) as resp:  # fmt: skip
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = sse(resp)
    assert events[-1] == "[DONE]"
    first, *middle, finish, usage, _ = events
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in [*middle, finish])
    assert text == full["choices"][0]["message"]["content"]
    assert finish["choices"][0]["finish_reason"] == "length"
    assert "system_fingerprint" not in finish  # include_usage 時放在 usage chunk
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 10
    assert usage["system_fingerprint"] == "llm-engine-test"
    assert all(e["id"] == first["id"] for e in events[:-1])


def test_seeded_sampling_is_reproducible(client):
    a = chat(client, temperature=1.0, top_k=20, seed=7, max_tokens=8, ignore_eos=True).json()
    b = chat(client, temperature=1.0, top_k=20, seed=7, max_tokens=8, ignore_eos=True).json()
    assert a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"]


def test_stop_string_ends_the_request(client):
    full = chat(client, temperature=0, max_tokens=20, ignore_eos=True).json()["choices"][0][
        "message"
    ]["content"]
    stop = full[5:8]
    r = chat(client, temperature=0, max_tokens=20, ignore_eos=True, stop=stop).json()
    choice = r["choices"][0]
    assert choice["finish_reason"] == "stop" and choice["stop_reason"] == stop
    assert choice["message"]["content"] == full[: full.index(stop)]
    assert r["usage"]["completion_tokens"] < 20


@pytest.mark.parametrize(
    ("body", "status", "etype", "param"),
    [
        ({"messages": MSG, "logit_bias": {"1": 5}}, 400, "BadRequestError", "logit_bias"),
        ({"messages": MSG, "frequency_penalty": 0.5}, 400, "BadRequestError", "frequency_penalty"),
        ({"messages": MSG, "temperature": "hot"}, 400, "Bad Request", "body.temperature"),
        ({"model": "tiny"}, 400, "Bad Request", "body.messages"),
        ({"messages": []}, 400, "BadRequestError", "messages"),
        ({"messages": MSG, "model": "gpt-4"}, 404, "NotFoundError", "model"),
        (
            {"messages": MSG, "stream_options": {"include_usage": True}},
            400,
            "BadRequestError",
            "stream_options",
        ),
        ({"messages": MSG, "tool_choice": "required"}, 400, "BadRequestError", "tool_choice"),
        ({"messages": MSG, "temperature": 3}, 400, "BadRequestError", "temperature"),
        ({"messages": MSG, "top_p": 0}, 400, "BadRequestError", "top_p"),
        ({"messages": MSG, "max_tokens": 1000}, 400, "BadRequestError", "max_tokens"),
        ({"messages": MSG, "stop": ["a", "b", "c", "d", "e"]}, 400, "BadRequestError", "stop"),
    ],
)
def test_errors_use_the_vllm_shape(client, body, status, etype, param):
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert (err["type"], err["param"], err["code"]) == (etype, param, status)
    if etype == "BadRequestError" and param:
        assert err["message"].endswith(")") and f"parameter={param}" in err["message"]


def test_default_valued_unsupported_fields_are_accepted(client):
    r = chat(
        client,
        n=1,
        frequency_penalty=0,
        logprobs=False,
        parallel_tool_calls=True,
        user="u",
        max_tokens=2,
    )
    assert r.status_code == 200, r.text


def test_tools_need_auto_tool_choice(client):
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    r = chat(client, tools=tools, max_tokens=2)
    assert r.status_code == 400 and "--enable-auto-tool-choice" in r.json()["error"]["message"]
    assert chat(client, tools=tools, tool_choice="none", max_tokens=2).status_code == 200


def test_invalid_json_and_content_type(client):
    r = client.post(
        "/v1/chat/completions", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert r.status_code == 400 and r.json()["error"]["type"] == "Bad Request"
    r = client.post("/v1/chat/completions", content=b"{}", headers={"content-type": "text/plain"})
    assert r.status_code == 400


def test_long_output_is_clamped_to_the_context(client, tiny_tok):
    n = len(tiny_tok.apply_chat_template(MSG, add_generation_prompt=True))
    r = chat(client, temperature=0, max_tokens=256, ignore_eos=True).json()
    assert (
        r["usage"]["completion_tokens"] == 256 - n and r["choices"][0]["finish_reason"] == "length"
    )


def test_completions_with_token_ids_and_text(client, tiny_model, tiny_tok):
    r = client.post(
        "/v1/completions",
        json={"prompt": [5, 6, 7], "temperature": 0, "max_tokens": 6, "ignore_eos": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    ids = greedy(tiny_model, [5, 6, 7], 6, stop_at_eos=False)
    # 結尾沒拼完的 UTF-8 byte 不輸出（和 vLLM 相同），整段 decode 會變成 U+FFFD
    assert body["choices"][0]["text"] == tiny_tok.decode(ids, skip_special_tokens=True).rstrip(
        "\ufffd"
    )
    assert body["object"] == "text_completion" and body["id"].startswith("cmpl-")
    assert body["usage"]["prompt_tokens"] == 3 and body["usage"]["completion_tokens"] == 6
    # 預設 max_tokens 是 16；null 也一樣
    r = client.post(
        "/v1/completions", json={"prompt": "hello", "max_tokens": None, "ignore_eos": True}
    )
    assert r.json()["usage"]["completion_tokens"] == 16
    with client.stream("POST", "/v1/completions", json={"prompt": [5, 6, 7], "temperature": 0, "max_tokens": 6,
                                                         "ignore_eos": True, "stream": True}) as resp:  # fmt: skip
        events = sse(resp)
    assert events[-1] == "[DONE]"
    assert "".join(e["choices"][0]["text"] for e in events[:-1]) == body["choices"][0]["text"]
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    bad = client.post("/v1/completions", json={"prompt": ["a", "b"]})
    assert bad.status_code == 400 and bad.json()["error"]["param"] == "prompt"


def test_overload_returns_503(server_factory, monkeypatch):
    from engine.server.async_engine import EngineOverloaded

    server = server_factory()

    def full(*_a, **_k):
        raise EngineOverloaded("full")

    with TestClient(build_app(server)) as c:
        monkeypatch.setattr(server.engine, "submit", full)
        r = chat(c, max_tokens=2)
        assert r.status_code == 503 and r.json()["error"]["type"] == "Service Unavailable"
        assert (
            'vllm:admission_rejections_total{model_name="tiny",reason="max_num_queued_reqs"} 1.0'
            in c.get("/metrics").text
        )


def test_metrics_use_vllm_names(client):
    chat(client, max_tokens=3, ignore_eos=True)
    text = client.get("/metrics").text
    for name in [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        'vllm:prompt_tokens_total{engine="0",model_name="tiny"}',
        "vllm:generation_tokens_total",
        'vllm:request_success_total{engine="0",finished_reason="length",model_name="tiny"} 1.0',
        "vllm:time_to_first_token_seconds_bucket",
        "vllm:e2e_request_latency_seconds_count",
        "vllm:inter_token_latency_seconds_bucket",
        "llm_engine:state_slot_usage_perc",
    ]:
        assert name in text, name


def test_completions_logprobs_zero_is_unsupported(client):
    # /v1/completions 的 logprobs=0 表示要回傳取樣 token 的 logprob，不是 no-op；chat 的 logprobs=false 才是
    r = client.post("/v1/completions", json={"prompt": "a", "max_tokens": 1, "logprobs": 0})
    assert r.status_code == 400 and r.json()["error"]["param"] == "logprobs"
    ok = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "a"}], "max_tokens": 1, "logprobs": False},
    )
    assert ok.status_code == 200


@pytest.mark.parametrize(
    ("field", "message"),
    [("repetition_penalty", "repetition_penalty must be a finite number, got nan."),
     ("temperature", "temperature must be a finite number, got nan. (parameter=temperature, value=nan)")],
)  # fmt: skip
def test_non_finite_sampling_values_use_vllm_messages(client, field, message):
    raw = '{"messages": [{"role": "user", "content": "q"}], "' + field + '": NaN}'
    r = client.post(
        "/v1/chat/completions", content=raw, headers={"content-type": "application/json"}
    )
    assert r.status_code == 400 and r.json()["error"]["message"] == message
