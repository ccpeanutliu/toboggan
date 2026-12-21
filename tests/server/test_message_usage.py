"""純文字 content part 正規化與 reasoning_tokens 精確計數的回歸測試（M3.5-D3）。"""

from __future__ import annotations

import copy

import pytest

from engine.server.app import _token_id
from engine.server.messages import normalize_messages
from engine.server.protocol import APIError
from tests.server.test_api_parsers import TOOLS, body, events, scripted_client

LONG_STOP = "__NONMATCHING_LONG_STOP_STRING_0123456789__"


def _stream_chat(client, payload: dict) -> list:
    req = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    with client.stream("POST", "/v1/chat/completions", json=req) as resp:
        assert resp.status_code == 200
        return events(resp)


def _expected_reasoning(tok, tokens: list[int]) -> int:
    """依實際產生的 token id 計算進入 </think> 或 <tool_call> 之前的非標記 reasoning token 數。"""
    think_start = _token_id(tok.hf, "<think>")
    end_ids = {
        i
        for i in (_token_id(tok.hf, "</think>"), _token_id(tok.hf, "<tool_call>"))
        if i is not None
    }
    count = 0
    for t in tokens:
        if t in end_ids:
            break
        if t != think_start:
            count += 1
    return count


def test_normalize_text_parts_all_roles_and_prompt_equivalence(tiny_tok, tiny_qwen3_8):
    """所有角色的文字 part 陣列皆以換行串接，不改動輸入，且 template prompt id 與純字串等價。"""
    part_msgs = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "sys1"}, {"type": "text", "text": "sys2"}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "u1"}, {"type": "text", "text": "u2"}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}],
            "reasoning": "r1",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Taipei"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [{"type": "text", "text": "t1"}, {"type": "text", "text": "t2"}],
        },
        {"role": "user", "content": []},
        {"role": "assistant", "content": None, "reasoning_content": "r2"},
        {"role": "user", "content": "plain"},
    ]
    snapshot = copy.deepcopy(part_msgs)
    norm = normalize_messages(part_msgs)
    assert part_msgs == snapshot  # 不修改原始輸入

    assert [m["content"] for m in norm] == [
        "sys1\nsys2",
        "u1\nu2",
        "a1\na2",
        "t1\nt2",
        "",
        "",
        "plain",
    ]
    assert norm[2]["reasoning"] == norm[2]["reasoning_content"] == "r1"
    assert norm[2]["tool_calls"][0]["function"]["arguments"] == {"city": "Taipei"}
    assert norm[5]["reasoning"] == norm[5]["reasoning_content"] == "r2"

    plain_msgs = [
        {"role": "system", "content": "sys1\nsys2"},
        {"role": "user", "content": "u1\nu2"},
        {
            "role": "assistant",
            "content": "a1\na2",
            "reasoning": "r1",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Taipei"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "t1\nt2"},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "", "reasoning_content": "r2"},
        {"role": "user", "content": "plain"},
    ]
    assert tiny_tok.apply_chat_template(
        norm, add_generation_prompt=True
    ) == tiny_tok.apply_chat_template(normalize_messages(plain_msgs), add_generation_prompt=True)

    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, "ok</think>done")
    with c:
        r1 = c.post("/v1/chat/completions", json=body(messages=part_msgs)).json()
        p1 = list(engine.last_stream.seq.prompt_ids)
        r2 = c.post("/v1/chat/completions", json=body(messages=plain_msgs)).json()
        p2 = list(engine.last_stream.seq.prompt_ids)
    assert p1 == p2
    assert r1["usage"]["prompt_tokens"] == r2["usage"]["prompt_tokens"] == len(p1)


@pytest.mark.parametrize(
    ("role", "bad_content"),
    [
        ("user", [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]),
        ("system", [{"type": "text"}]),
        ("tool", [{"type": "text", "text": 123}]),
        ("assistant", ["plain"]),
        ("user", 42),
        ("user", {"type": "text", "text": "not a list"}),
    ],
)
def test_malformed_content_returns_400(tiny_tok, tiny_qwen3_8, role, bad_content):
    """非 text part、缺少或非字串 text、非法 content 型別都回 APIError 400（param=messages）。"""
    msgs = [{"role": role, "content": bad_content}]
    with pytest.raises(APIError) as exc_info:
        normalize_messages(msgs)
    assert exc_info.value.status == 400 and exc_info.value.param == "messages"

    c, _ = scripted_client(tiny_tok, tiny_qwen3_8, "y")
    with c:
        resp = c.post("/v1/chat/completions", json=body(messages=msgs))
    assert resp.status_code == 400 and resp.json()["error"]["param"] == "messages"


@pytest.mark.parametrize("text", ["abc</think>answer", "<think>abc</think>answer"])
def test_reasoning_tokens_unaffected_by_long_stop_buffer(tiny_tok, tiny_qwen3_8, text):
    """長非命中 stop 字串造成 OutputProcessor 延後吐字時，reasoning_tokens 仍精確且串流與非串流一致。"""
    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, text)
    expected_reasoning = _expected_reasoning(tiny_tok, engine.tokens)
    expected_completion = len(engine.tokens)

    with c:
        no_stop = c.post("/v1/chat/completions", json=body()).json()
        with_stop = c.post("/v1/chat/completions", json=body(stop=[LONG_STOP])).json()
        ev = _stream_chat(c, body(stop=[LONG_STOP]))

    for resp in (no_stop, with_stop):
        choice = resp["choices"][0]
        assert choice["message"]["reasoning"] == "abc"
        assert choice["message"]["content"] == "answer"
        assert choice["finish_reason"] == "stop" and choice["stop_reason"] is None
        usage = resp["usage"]
        assert usage["completion_tokens"] == expected_completion
        assert usage["total_tokens"] == usage["prompt_tokens"] + expected_completion
        assert usage["completion_tokens_details"]["reasoning_tokens"] == expected_reasoning

    assert ev[-1] == "[DONE]" and ev[-2]["choices"] == []
    assert ev[-2]["usage"] == with_stop["usage"]
    assert ev[-3]["choices"][0]["stop_reason"] is None


def test_matching_multitoken_stop_after_think_end(tiny_tok, tiny_qwen3_8):
    """</think> 之後跨多個 token 的命中 stop 字串：含觸發 token 一次、之後不計、stop_reason 正確。"""
    stop_str = "alpha_beta_gamma"
    assert len(tiny_tok.encode(stop_str, add_special_tokens=False)) > 1
    text = f"abc</think>answer{stop_str}trailing"

    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, text)
    expected_reasoning = _expected_reasoning(tiny_tok, engine.tokens)
    # 找出第一個讓解碼文字包含 stop_str 的 token 位置（1-based），即觸發 stop 的 token 數
    trigger_len = next(
        k
        for k in range(1, len(engine.tokens) + 1)
        if stop_str in tiny_tok.decode(engine.tokens[:k], skip_special_tokens=True)
    )
    assert trigger_len < len(engine.tokens)

    with c:
        full = c.post("/v1/chat/completions", json=body(stop=[stop_str])).json()
        aborted = engine.last_stream.aborted
        ev = _stream_chat(c, body(stop=[stop_str]))

    choice = full["choices"][0]
    assert aborted is True
    assert choice["message"]["reasoning"] == "abc"
    assert choice["message"]["content"] == "answer"
    assert choice["finish_reason"] == "stop" and choice["stop_reason"] == stop_str
    usage = full["usage"]
    assert usage["completion_tokens"] == trigger_len
    assert usage["total_tokens"] == usage["prompt_tokens"] + trigger_len
    assert usage["completion_tokens_details"]["reasoning_tokens"] == expected_reasoning

    assert ev[-1] == "[DONE]" and ev[-2]["choices"] == []
    assert ev[-2]["usage"] == full["usage"]
    assert ev[-3]["choices"][0]["finish_reason"] == "stop"
    assert ev[-3]["choices"][0]["stop_reason"] == stop_str


def test_implicit_tool_call_ends_reasoning_and_disabled_thinking(tiny_tok, tiny_qwen3_8):
    """沒有 </think> 時遇到 <tool_call> 即結束 reasoning 計數；關閉 thinking 時為 0。"""
    implicit = (
        "plan first\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>"
    )
    c, engine = scripted_client(tiny_tok, tiny_qwen3_8, implicit)
    expected_reasoning = _expected_reasoning(tiny_tok, engine.tokens)
    with c:
        full = c.post("/v1/chat/completions", json=body(tools=TOOLS, stop=[LONG_STOP])).json()
        ev = _stream_chat(c, body(tools=TOOLS, stop=[LONG_STOP]))

    choice = full["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["stop_reason"] is None
    assert full["usage"]["completion_tokens"] == len(engine.tokens)
    assert full["usage"]["completion_tokens_details"]["reasoning_tokens"] == expected_reasoning
    assert ev[-2]["usage"] == full["usage"]

    c2, engine2 = scripted_client(tiny_tok, tiny_qwen3_8, "<think>abc</think>answer")
    with c2:
        disabled = c2.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "q"}],
                "reasoning_effort": "none",
                "stop": [LONG_STOP],
            },
        ).json()
    d_choice = disabled["choices"][0]
    assert d_choice["message"]["reasoning"] is None
    assert d_choice["message"]["content"] == "<think>abc</think>answer"
    assert d_choice["stop_reason"] is None
    assert disabled["usage"]["completion_tokens"] == len(engine2.tokens)
    assert disabled["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


def test_unknown_token_fallback_is_not_marker():
    """未知標記退回 unk_token_id 或 None 時，不得被當成 reasoning marker id。"""

    class _DummyHF:
        unk_token_id = 0
        unk_token = "<unk>"

        def convert_tokens_to_ids(self, token: str):
            return {"</think>": 42, "<tool_call>": 0}.get(token)

    hf = _DummyHF()
    assert _token_id(hf, "</think>") == 42
    assert _token_id(hf, "<tool_call>") is None
    assert _token_id(hf, "<think>") is None
