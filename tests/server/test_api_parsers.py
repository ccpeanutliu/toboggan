"""reasoning 與 tool parser 接上 API 的結果。tiny 模型的輸出是亂碼，所以這裡用照稿輸出的 engine。"""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from engine.core.sequence import Sequence
from engine.server.app import Server, ServerConfig, build_app
from engine.server.async_engine import RequestTimes, StepUpdate

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    }
]
SCRIPT_TOOL = (
    "Need weather.\n</think>\n\nLet me check.\n\n<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\nTaipei\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
)


class ScriptedStream:
    def __init__(self, prompt_ids, tokens, reason):
        self.seq = Sequence(prompt_ids, None)
        self.times = RequestTimes()
        self.tokens, self.reason = tokens, reason
        self.aborted = False

    def abort(self):
        self.aborted = True

    async def __aiter__(self):
        for i, t in enumerate(self.tokens):
            await asyncio.sleep(0)
            last = i == len(self.tokens) - 1
            yield StepUpdate(
                [t], last, self.reason if last else None, len(self.seq.prompt_ids), i + 1
            )


class ScriptedEngine:
    healthy = True

    def __init__(self, tokens, reason):
        self.tokens, self.reason = tokens, reason

    def start(self, loop=None):
        pass

    def stop(self):
        pass

    def submit(self, prompt_ids, params):
        self.params = params
        self.last_stream = ScriptedStream(prompt_ids, self.tokens, self.reason)
        return self.last_stream


def scripted_client(tok, path, text, reason="stop", **cfg):
    tokens = tok.encode(text, add_special_tokens=False) + (
        [tok.eos_token_id] if reason == "stop" else []
    )
    config = dict(served_names=["m"], model_root=str(path), max_model_len=4096,
                  reasoning_parser="qwen3", tool_parser="qwen3_coder")  # fmt: skip
    config.update(cfg)
    engine = ScriptedEngine(tokens, reason)
    return TestClient(build_app(Server(ServerConfig(**config), engine, tok))), engine


def body(**kw):
    return {"messages": [{"role": "user", "content": "weather?"}], "chat_template_kwargs": {"enable_thinking": True}, **kw}  # fmt: skip


def events(resp):
    out = []
    for line in resp.iter_lines():
        if line:
            data = line.removeprefix("data: ")
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


def test_reasoning_and_tool_call_non_streaming(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    with c:
        r = c.post("/v1/chat/completions", json=body(tools=TOOLS)).json()
    choice = r["choices"][0]
    msg = choice["message"]
    assert msg["reasoning"] == "Need weather.\n"
    assert msg["content"] == "Let me check."
    [call] = msg["tool_calls"]
    assert call["type"] == "function" and call["id"].startswith("chatcmpl-tool-")
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Taipei", "days": 3}'}
    assert choice["finish_reason"] == "tool_calls" and choice["stop_reason"] is None
    details = r["usage"]["completion_tokens_details"]
    assert 0 < details["reasoning_tokens"] < r["usage"]["completion_tokens"]


def test_reasoning_and_tool_call_streaming(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    with c, c.stream("POST", "/v1/chat/completions", json=body(tools=TOOLS, stream=True)) as resp:
        ev = events(resp)
    deltas = [e["choices"][0]["delta"] for e in ev[1:-1]]
    assert "".join(d.get("reasoning", "") for d in deltas) == "Need weather.\n"
    assert "".join(d.get("content", "") for d in deltas).strip() == "Let me check."
    calls = [tc for d in deltas for tc in d.get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["index"] == 0
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Taipei", "days": 3}
    assert ev[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert ev[-2]["system_fingerprint"] is None  # 沒有 include_usage：fingerprint 放在 finish chunk


def test_tool_choice_none_strips_markup(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    with c:
        msg = c.post("/v1/chat/completions", json=body(tools=TOOLS, tool_choice="none")).json()[
            "choices"
        ][0]
    assert "tool_calls" not in msg["message"] and msg["finish_reason"] == "stop"
    assert "<tool_call>" not in msg["message"]["content"]


def test_without_tools_markup_is_content(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    with c:
        msg = c.post("/v1/chat/completions", json=body()).json()["choices"][0]["message"]
    assert msg["reasoning"] == "Need weather.\n" and "<tool_call>" in msg["content"]


def test_length_cut_in_reasoning_has_no_content(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "still thinking about it", reason="length")
    with c:
        r = c.post("/v1/chat/completions", json=body()).json()["choices"][0]
    assert (
        r["message"]["reasoning"] == "still thinking about it" and r["message"]["content"] is None
    )
    assert r["finish_reason"] == "length"


@pytest.mark.parametrize("effort,thinking", [("none", False), ("high", True)])
def test_reasoning_effort_sets_enable_thinking(tiny_tok, tiny_qwen3_8, effort, thinking):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "<think>x</think>y")
    with c:
        msg = c.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "q"}], "reasoning_effort": effort},
        ).json()["choices"][0]["message"]
    if thinking:
        assert (msg["reasoning"], msg["content"]) == ("x", "y")
    else:  # enable_thinking=false：vLLM 不解析 reasoning
        assert msg["reasoning"] is None and msg["content"] == "<think>x</think>y"


def test_thinking_default_follows_the_prompt(tiny_tok, tiny_qwen3_8):
    # tiny 的 chat template 預設開 thinking，prompt 以 "<think>\n" 結尾：沒有 </think> 的輸出全部是 reasoning
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "plain answer")
    with c:
        m = c.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]}
        ).json()
    m = m["choices"][0]["message"]
    assert m["reasoning"] == "plain answer" and m["content"] is None


# ---- 審查後補的（2026-12-10）----

CALL = SCRIPT_TOOL[SCRIPT_TOOL.index("<tool_call>") :]


def test_truncated_tool_call_is_returned(tiny_tok, tiny_qwen3_8):
    # vLLM 在 finish 時補上沒收尾的 tool call：有名稱就回傳，arguments 只含已關閉的參數
    text = "x</think>Ok.<tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n<parameter=days>\n3"
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, text, reason="length")
    with c:
        choice = c.post("/v1/chat/completions", json=body(tools=TOOLS)).json()["choices"][0]
    [call] = choice["message"]["tool_calls"]
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Taipei"}'}
    assert choice["finish_reason"] == "length"  # 只有引擎回 stop 時才改成 tool_calls


@pytest.mark.parametrize("stream", [False, True])
def test_tool_choice_none_keeps_text_after_the_call(tiny_tok, tiny_qwen3_8, stream):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "R</think>A " + CALL + " B")
    with c:
        if stream:
            with c.stream("POST", "/v1/chat/completions", json=body(tools=TOOLS, tool_choice="none", stream=True)) as resp:  # fmt: skip
                ev = events(resp)
            content = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[1:-1])
        else:
            r = c.post("/v1/chat/completions", json=body(tools=TOOLS, tool_choice="none")).json()
            content = r["choices"][0]["message"]["content"]
    assert content == "A  B"


def test_top_level_reasoning_effort_overrides_template_kwargs(tiny_tok, tiny_qwen3_8):
    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, "<think>x</think>y")
    msgs = [{"role": "user", "content": "q"}]
    with c:
        # vLLM merge_kwargs：頂層的 reasoning_effort 蓋過 kwargs 的；enable_thinking 只在使用者沒設時才推出來
        m1 = c.post("/v1/chat/completions", json={"messages": msgs, "reasoning_effort": "none",
                    "chat_template_kwargs": {"reasoning_effort": "high"}}).json()  # fmt: skip
        m2 = c.post("/v1/chat/completions", json={"messages": msgs, "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": True}}).json()  # fmt: skip
    assert m1["choices"][0]["message"]["reasoning"] is None
    assert m2["choices"][0]["message"]["reasoning"] == "x"


def test_chat_template_in_kwargs_is_refused(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "y")
    with c:
        r = c.post(
            "/v1/chat/completions", json=body(chat_template_kwargs={"chat_template": "{{ 1 }}"})
        )
    assert r.status_code == 400 and "--trust-request-chat-template" in r.json()["error"]["message"]


def test_hf_control_kwargs_do_not_change_tokenization(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "y")
    kw = {
        "enable_thinking": True,
        "return_tensors": "pt",
        "truncation": True,
        "max_length": 3,
        "tokenize": False,
    }
    with c:
        a = c.post("/v1/chat/completions", json=body()).json()
        b = c.post("/v1/chat/completions", json=body(chat_template_kwargs=kw)).json()
    assert a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"] > 3


def test_invalid_tool_definition_is_400(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "y")
    bad = [{"type": "function", "function": {"name": "f", "parameters": "not a schema"}}]
    with c:
        r = c.post("/v1/chat/completions", json=body(tools=bad))
    assert r.status_code == 400 and r.json()["error"]["param"].startswith("body.tools")


def test_value_error_from_sampling_is_400_json(tiny_tok, tiny_qwen3_8):
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "y")
    raw = '{"messages": [{"role": "user", "content": "q"}], "repetition_penalty": NaN}'
    with c:
        r = c.post(
            "/v1/chat/completions", content=raw, headers={"content-type": "application/json"}
        )
    assert r.status_code == 400 and r.json()["error"]["type"] == "BadRequestError"


def _break_parser(monkeypatch):
    import engine.server.parser as parser_mod

    def boom(*_a, **_k):
        raise RuntimeError("coerce broke")

    monkeypatch.setattr(parser_mod, "fix_arg_types", boom)


def test_unexpected_error_non_streaming_is_500_json(tiny_tok, tiny_qwen3_8, monkeypatch):
    _break_parser(monkeypatch)
    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    # starlette 送出 500 之後仍會把例外往上丟（和 vLLM 一樣會記 traceback），TestClient 預設會重新丟出
    c = TestClient(c.app, raise_server_exceptions=False)
    with c:
        r = c.post("/v1/chat/completions", json=body(tools=TOOLS))
    assert r.status_code == 500 and r.json()["error"]["type"] == "InternalServerError"


def test_unexpected_error_while_streaming_sends_error_chunk_then_done(
    tiny_tok, tiny_qwen3_8, monkeypatch
):
    _break_parser(monkeypatch)
    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, SCRIPT_TOOL)
    with c, c.stream("POST", "/v1/chat/completions", json=body(tools=TOOLS, stream=True)) as resp:
        ev = events(resp)
    assert ev[-1] == "[DONE]" and ev[-2]["error"]["code"] == 500
    assert engine.last_stream.aborted  # 還沒結束的 request 被 abort
