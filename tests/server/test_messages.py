"""messages 整理（vLLM chat_message.py 的純文字部分）。"""

from __future__ import annotations

import pytest

from engine.server.messages import normalize_messages
from engine.server.protocol import APIError


def call(args):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": args}}]}  # fmt: skip


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ({"a": 1}, {"a": 1}),
        ("", {}),
        (None, {}),
        ("not json", {}),
        ("[1, 2]", {}),
    ],
)
def test_tool_call_arguments_become_mappings(args, expected):
    [m] = normalize_messages([call(args)])
    assert m["tool_calls"][0]["function"]["arguments"] == expected
    assert m["content"] == ""


def test_reasoning_fields_and_tool_content():
    msgs = normalize_messages(
        [
            {"role": "assistant", "content": "a", "reasoning": "r", "tool_calls": []},
            {"role": "assistant", "content": "b", "reasoning_content": "q"},
            {
                "role": "tool",
                "tool_call_id": "c",
                "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}],
            },
        ]
    )
    assert msgs[0]["reasoning_content"] == "r" and "tool_calls" not in msgs[0]
    assert msgs[1]["reasoning"] == "q"
    assert msgs[2]["content"] == "x\ny"


def test_bad_messages_are_400():
    with pytest.raises(APIError, match="role"):
        normalize_messages([{"content": "x"}])
    with pytest.raises(APIError, match="type 'function'"):
        normalize_messages(
            [{"role": "assistant", "tool_calls": [{"type": "custom", "function": {}}]}]
        )


def test_tool_round_trip_through_the_template(tiny_tok):
    msgs = normalize_messages([{"role": "user", "content": "q"}, call('{"city": "Taipei"}'),
                               {"role": "tool", "tool_call_id": "c", "content": "sunny"}])  # fmt: skip
    assert tiny_tok.apply_chat_template(msgs, add_generation_prompt=True)
