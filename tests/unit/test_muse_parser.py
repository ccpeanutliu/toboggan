"""Muse output boundaries based on the fixed 4bc2b405 assistant serialization."""

import json

import pytest

from engine.server.muse_parser import MuseOutputParser

START = "<|start|>assistant"
EOM, EOT = "<|eom|>", "<|eot|>"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "fields": {"type": "array", "items": {"type": "string"}},
                    "filter": {"type": "object"},
                    "exact": {"type": "boolean"},
                    "lang": {"type": ["string", "null"]},
                    "x&y": {"type": "number"},
                },
                "required": ["query"],
            },
        },
    },
    {"type": "function", "function": {"name": "ping"}},
]


def _message(recipient, body, end=EOT):
    return f"{START} to={recipient}<|message|>{body}{end}"


def _atem(name, **params):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>'


def _run(parts, *, truncated=False, keep=True):
    parser = MuseOutputParser(tools=TOOLS, keep_tool_calls=keep)
    deltas = [parser.feed(part) for part in parts]
    deltas.append(parser.finish(truncated=truncated))
    result = parser.result()
    assert not parser.finish() and not parser.feed("ignored")
    assert result.reasoning is None and not any(d.reasoning for d in deltas)
    assert "".join(d.content for d in deltas) == (result.content or "")
    assert [c for d in deltas for c in d.tool_calls] == result.tool_calls
    assert "private" not in repr(deltas) and "private" not in repr(result)
    return parser.invalid, result


def test_every_boundary_unicode_and_multiple_recipients():
    params = {
        "query": "  東京 & 台北\n2 < 5 🙂  ",
        "limit": "8",
        "fields": '["標題", "內容"]',
        "filter": '{"城市": "東京"}',
        "exact": "true",
        "lang": "null",
        "x&amp;y": "0.25",
    }
    text = (
        _message("self", "private", EOM).removeprefix(START)
        + _message("commentary", "查詢中…", EOM)
        + _message("search", _atem("search", **params), EOM)
        + _message("ping", _atem("ping"), EOT)
    )
    for parts in [[text], list(text), *[[text[:i], text[i:]] for i in range(len(text) + 1)]]:
        invalid, result = _run(parts)
        assert not invalid and result.content == "查詢中…"
        a, b = result.tool_calls
        assert a.name == "search" and b.name == "ping" and a.id != b.id
        assert json.loads(a.arguments) == {
            "query": params["query"],
            "limit": 8,
            "fields": ["標題", "內容"],
            "filter": {"城市": "東京"},
            "exact": True,
            "lang": None,
            "x&y": 0.25,
        }
        assert json.loads(b.arguments) == {}


def test_only_explicit_public_body_is_sent_before_finish():
    parser = MuseOutputParser()
    assert not parser.feed(" to=self<|message|>private")
    assert parser.in_reasoning
    assert not parser.feed(EOM)
    assert not parser.in_reasoning
    assert parser.feed(START + " to=user<|message|>好🙂<").content == "好🙂"
    assert parser.feed("|eot|>private").content == ""
    assert not parser.finish()
    assert parser.result().content == "好🙂"
    assert parser.result().reasoning is None


@pytest.mark.parametrize("marker", [EOT, "<|end_of_text|>", ""])
def test_user_stream_every_split_and_normal_eos_stripping(marker):
    text = _message("self", "private", EOM) + _message("user", "答覆 < 10\n🙂", marker)
    for i in range(len(text) + 1):
        invalid, result = _run([text[:i], text[i:]])
        assert not invalid and result.content == "答覆 < 10\n🙂"


@pytest.mark.parametrize(
    "body",
    [
        _atem("ping"),
        _atem("search"),
        _atem("search", query="ok", extra="no"),
        _atem("search", query="ok", limit="true"),
        _atem("search", query="ok", limit="3.5"),
        _atem("search", query="ok", fields="[1]"),
        _atem("search", query="ok", filter='{"dup":1,"dup":2}'),
        _atem("search", query="ok", filter='{"num":1e999}'),
        _atem("search", query="ok", filter="<!DOCTYPE a>"),
        _atem("search", query="ok", limit="7").replace('name="limit"', 'name="query"'),
        _atem("search", query="ok") + _atem("ping"),
        _atem("search", query="ok")[:-1],
        _atem("search", query="ok") + "trailing text",
        "private",
    ],
)
def test_bad_atem_never_turns_into_text_or_call(body):
    invalid, result = _run(_message("search", body))
    assert invalid and not result.content and not result.tool_calls


def test_no_tool_on_unknown_recipient_choice_none_or_truncation():
    body = _atem("ping")
    invalid, result = _run([_message("unknown", body)])
    assert invalid and not result.tool_calls and not result.content
    _, result = _run([_message("ping", body)], keep=False)
    assert not result.tool_calls and not result.content
    text = _message("ping", body, "")
    assert len(_run([text])[1].tool_calls) == 1  # normal EOS stripped by OutputProcessor
    for i in range(len(text) + 1):
        _, result = _run([text[:i]], truncated=True)
        assert not result.tool_calls and not result.content


def test_malformed_or_missing_header_and_truncated_private_output_are_never_public():
    for text in (
        "private",
        " to=self<|message|>private",
        " to=self<|message|>private<|start|>assistant to=user<|message|>private",
        " to=bogus<|message|>private",
        " to=user<|message|><|unknown|>private",
        " to=self<|message|>private<|eom|> to=user<|message|>private",
    ):
        _, result = _run(list(text), truncated=True)
        assert not result.content and not result.tool_calls


@pytest.mark.parametrize("recipient", ["user", "commentary"])
@pytest.mark.parametrize("truncated", [False, True])
def test_literal_less_than_is_not_an_unfinished_control(recipient, truncated):
    _, result = _run(list(_message(recipient, "比較符號 <", "")), truncated=truncated)
    assert result.content == "比較符號 <"
    _, result = _run(list(_message(recipient, "答案<|eo", "")), truncated=truncated)
    assert result.content == "答案"
