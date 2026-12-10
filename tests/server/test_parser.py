"""Qwen3 reasoning / qwen3_coder tool parser：對照 vLLM v0.35.0 的行為（規格見 M3 devlog）。"""

from __future__ import annotations

import json
import random

import pytest

from engine.server.parser import Qwen3OutputParser, prompt_starts_in_reasoning
from engine.server.schema_coerce import coerce_to_schema_type

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "opts": {"type": "object", "properties": {"n": {"type": "number"}}},
                },
            },
        },
    }
]

CALL = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n"
    '<parameter=opts>\n{"n": "2.5"}\n</parameter>\n</function>\n</tool_call>'
)


def make(**kw):
    args = dict(
        reasoning=True, start_in_reasoning=True, parse_tools=True, keep_tool_calls=True, tools=TOOLS
    )
    args.update(kw)
    return Qwen3OutputParser(**args)


def run(text, **kw):
    p = make(**kw)
    p.feed(text)
    p.finish()
    return p.result()


def stream(text, seed=0, **kw):
    """隨機切段餵入，回傳串流 delta 拼起來的結果。"""
    rng = random.Random(seed)
    p = make(**kw)
    r = c = ""
    calls = []
    i = 0
    while i < len(text):
        n = rng.randint(1, 6)
        d = p.feed(text[i : i + n])
        i += n
        r, c, calls = r + d.reasoning, c + d.content, calls + d.tool_calls
    d = p.finish()
    return r + d.reasoning, c + d.content, calls + d.tool_calls, p.result()


def test_reasoning_then_content_keeps_whitespace():
    out = run("<think>\nR\n</think>\n\nA")
    assert (out.reasoning, out.content, out.tool_calls) == ("\nR\n", "\n\nA", [])


def test_without_think_end_everything_is_reasoning():
    out = run("just thinking, cut off")
    assert out.reasoning == "just thinking, cut off" and out.content is None


def test_prompt_closed_reasoning_starts_in_content_and_drops_duplicate_close():
    out = run("Hello</think> world", start_in_reasoning=False)
    assert out.reasoning is None and out.content == "Hello world"


def test_tool_call_with_schema_coercion_and_stripped_content():
    out = run("R</think>\n\nLet me check.\n\n" + CALL + "\nafter text")
    assert out.reasoning == "R"
    assert out.content == "Let me check."  # 只留第一個 call 之前的文字，strip
    [call] = out.tool_calls
    assert (
        call.name == "get_weather" and call.id.startswith("chatcmpl-tool-") and len(call.id) == 30
    )
    assert json.loads(call.arguments) == {
        "city": "Taipei",
        "days": 3,
        "metric": True,
        "opts": {"n": "2.5"},
    }  # vLLM 不往字串解析出的物件裡遞迴
    assert call.arguments.startswith('{"city": "Taipei", "days": 3')  # json.dumps 預設分隔符號


def test_tool_call_ends_reasoning_implicitly_and_content_is_none():
    out = run("thinking " + CALL)
    assert out.reasoning == "thinking " and out.content is None and len(out.tool_calls) == 1


def test_unclosed_parameter_tolerated_and_unknown_keys_stay_strings():
    out = run(
        "</think><tool_call><function=get_weather><parameter=days>4<parameter=x>5</parameter></function></tool_call>"
    )
    assert json.loads(out.tool_calls[0].arguments) == {"days": 4, "x": "5"}


def test_two_calls_and_function_without_tool_call_tag():
    text = (
        "</think>"
        + CALL
        + "\n"
        + CALL.replace("Taipei", "Tokyo")
        + "<function=get_weather></function>"
    )
    out = run(text)
    assert [json.loads(c.arguments).get("city") for c in out.tool_calls] == [
        "Taipei",
        "Tokyo",
        None,
    ]


def test_truncated_tool_call_keeps_name_and_closed_params():
    # vLLM 在 finish 時補上 TOOL_CALL_END：有名稱就回傳，沒關閉的參數不算
    out = run("</think>Sure. <tool_call>\n<function=get_weather>\n<parameter=city>\nTai")
    assert [(c.name, c.arguments) for c in out.tool_calls] == [("get_weather", "{}")]
    assert out.content == "Sure."
    out = run(
        "</think><tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n"
        "<parameter=days>\n3"
    )
    assert [json.loads(c.arguments) for c in out.tool_calls] == [{"city": "Taipei"}]


def test_truncated_inside_name_returns_partial_name():
    # qwen3 的設定不檢查名稱是否在 tools 裡（validate_tool_names=False）
    out = run("</think><tool_call>\n<function=get_wea")
    assert [(c.name, c.arguments) for c in out.tool_calls] == [("get_wea", "{}")]


def test_truncated_before_name_returns_no_call():
    out = run("</think>Hi <tool_call>\n")
    assert out.tool_calls == [] and out.content == "Hi "


def test_tool_choice_none_removes_markup_without_returning_calls():
    out = run("</think>A " + CALL + " B", keep_tool_calls=False)
    assert out.tool_calls == [] and out.content == "A  B"


def test_without_tool_parser_markup_stays_in_content():
    out = run("R" + CALL, parse_tools=False)
    assert out.reasoning == "R" and out.content == CALL and out.tool_calls == []


def test_thinking_disabled_keeps_think_tags_as_text():
    out = run("<think>x</think>y", reasoning=False)
    assert out.reasoning is None and out.content == "<think>x</think>y"


@pytest.mark.parametrize(
    "text",
    [
        "<think>\nR\n</think>\n\nA <b>bold</b> 中文",
        "R</think>\n\nLet me check.\n\n" + CALL + "\n",
        "thinking " + CALL + CALL,
        "</think>Sure. <tool_call>\n<function=get_weather>\n<parameter=city>\nTai",
        "no close <thin",
    ],
)
@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_streaming_matches_non_streaming(text, seed, keep):
    r, c, calls, final = stream(text, seed, keep_tool_calls=keep)
    assert (r or None) == final.reasoning
    assert [x.id for x in calls] == [x.id for x in final.tool_calls]
    if final.tool_calls:
        assert c.strip() == (final.content or "")
    else:
        assert (c or None) == final.content


def test_streaming_holds_tag_prefixes():
    p = make()
    assert p.feed("abc</thi").reasoning == "abc"
    d = p.feed("nk>x")
    assert d.reasoning == "" and d.content == "x"
    assert p.feed("  ").content == ""  # 有 tool 時結尾空白先留著
    assert p.finish().content == "  " and p.result().content == "x  "


def test_prompt_start_state():
    ids = {"think_start": 1, "think_end": 2, "im_start": 3, "im_end": 4}
    assert prompt_starts_in_reasoning([3, 9, 4, 3, 9, 1, 9], ids)
    assert not prompt_starts_in_reasoning([3, 9, 1, 9, 2, 9], ids)
    assert prompt_starts_in_reasoning([3, 9, 1, 2, 4, 3, 9], ids)  # 舊回合的 </think> 不算
    assert prompt_starts_in_reasoning([9, 9], ids)


def test_coercion_matches_vllm_semantics():
    assert coerce_to_schema_type("3.0", "number") == 3 and isinstance(
        coerce_to_schema_type("3.0", "number"), int
    )
    assert coerce_to_schema_type("5", ["string", "integer"]) == 5
    assert coerce_to_schema_type("inf", "number") == "inf"
    assert coerce_to_schema_type("NULL", ["null", "string"]) is None
    assert coerce_to_schema_type("[1e999]", "array") == "[1e999]"
    assert coerce_to_schema_type("x", "any") == "x"
