"""Muse text chat validation in front of the unmodified HF tokenizer and template."""

from copy import deepcopy

import pytest

from engine.frontend.muse import muse_chat_prompt, muse_tools, validate_arguments
from tools.golden.muse_prompts import muse_prompts, template_kwargs

SCHEMA = {
    "type": "object",
    "required": ["city"],
    "properties": {
        "city": {"type": "string"},
        "unit": {"enum": ["C", "F"]},
        "days": {"type": "array", "items": {"type": "integer"}},
        "detail": {
            "type": "object",
            "properties": {"wind": {"type": "boolean"}},
            "additionalProperties": False,
        },
    },
}
WEATHER = {"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}
USER = {"role": "user", "content": "新竹今天呢？🌀"}
CALL = {
    "type": "function",
    "id": "weather-1",
    "function": {"name": "weather", "arguments": '{"city":"新竹"}'},
}
ASK = {"role": "assistant", "content": None, "tool_calls": [CALL]}
ANSWER = {"role": "tool", "content": "有風", "tool_call_id": "weather-1"}


class Spy:
    def apply_chat_template(self, messages, **kwargs):
        self.history = messages
        self.options = kwargs
        return [7, 42]


def test_multiround_tool_results_by_id_and_unambiguous_name():
    second = {**CALL, "id": "weather-2"}
    messages = [
        USER,
        ASK,
        ANSWER,
        {"role": "assistant", "content": "有風。"},
        USER,
        {**ASK, "tool_calls": [second]},
        {"role": "tool", "name": "weather", "content": "22°C"},
    ]
    original = deepcopy(messages)
    tok = Spy()
    assert muse_chat_prompt(tok, messages, tools=[WEATHER]) == [7, 42]
    assert tok.options == {"tools": [WEATHER], "add_generation_prompt": True}
    assert tok.history[1]["tool_calls"][0]["function"]["arguments"] == {"city": "新竹"}
    assert tok.history[2]["name"] == "weather"
    assert tok.history[-1]["tool_call_id"] == "weather-2"
    assert messages == original


def test_muse_prompt_options_and_text_parts():
    tok = Spy()
    parts = [{"type": "text", "text": "中"}, {"type": "text", "text": "文"}]
    muse_chat_prompt(
        tok,
        [{"role": "developer", "content": "翻譯"}, {"role": "user", "content": parts}],
        reasoning_effort="high",
        chat_template_kwargs={"reasoning_effort": "low", "current_date": "2027-01-01"},
    )
    assert tok.history[-1]["content"] == parts
    assert tok.options["reasoning_effort"] == "high"
    assert "enable_thinking" not in tok.options


def test_all_frozen_chat_examples_reach_the_template():
    tok = Spy()
    checked = 0
    for prompt in muse_prompts():
        if prompt.kind == "chat":
            muse_chat_prompt(
                tok,
                prompt.messages,
                tools=prompt.tools,
                chat_template_kwargs=template_kwargs(prompt.id),
            )
            assert tok.options["tools"] == prompt.tools
            assert tok.options["add_generation_prompt"]
            assert tok.options["current_date"] == "2027-01-01"
            checked += 1
    assert checked == 12


@pytest.mark.parametrize(
    "options",
    [
        {"reasoning_effort": "off"},
        {"enable_thinking": False},
        {"truncation": True},
        {"chat_template": "custom"},
        {"current_date": "2026-02-30"},
        {"current_date": "<|eot|>"},
    ],
)
def test_invalid_or_unsafe_template_options(options):
    with pytest.raises(ValueError):
        muse_chat_prompt(Spy(), [USER], chat_template_kwargs=options)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "robot", "content": "hello"}],
        [{**USER, "content": [{"type": "image_url", "image_url": "x"}]}],
        [{**USER, "content": [{"type": "video", "url": "x"}]}],
        [{**USER, "audio": {}}],
        [USER, ANSWER],
        [USER, ASK],
        [USER, ASK, USER, ANSWER],
        [USER, ASK, {**ANSWER, "name": "different"}],
        [USER, ASK, {**ANSWER, "tool_call_id": "x"}],
        [USER, ASK, ANSWER, ANSWER],
        [USER, ASK, ANSWER, ASK, ANSWER],
        [
            USER,
            {**ASK, "tool_calls": [CALL, {**CALL, "id": "other"}]},
            {"role": "tool", "name": "weather", "content": "ok"},
        ],
    ],
)
def test_invalid_messages_never_reach_jinja(messages):
    with pytest.raises(ValueError):
        muse_chat_prompt(None, messages, tools=[WEATHER])


@pytest.mark.parametrize(
    "args",
    [
        "{",
        "[]",
        "null",
        '{"city":"A","city":"B"}',
        '{"city":NaN}',
        {},
        {"city": 3},
        {"city": "A", "x": 1},
        {"city": "A", "days": [True]},
        {"city": "A", "unit": "K"},
        {"city": "A", "detail": {"wind": 0}},
    ],
)
def test_bad_arguments_are_not_replaced_with_empty_objects(args):
    call = {**CALL, "function": {"name": "weather", "arguments": args}}
    with pytest.raises(ValueError):
        muse_chat_prompt(None, [USER, {**ASK, "tool_calls": [call]}, ANSWER], tools=[WEATHER])


@pytest.mark.parametrize("name", ["self", "user", "commentary", "a\nb", "a b", "x" * 65, ""])
def test_reserved_and_invalid_recipients(name):
    with pytest.raises(ValueError):
        muse_tools([{"type": "function", "function": {"name": name}}])


def test_schema_subset_and_duplicate_names():
    validate_arguments({"city": "A", "days": [1, 2], "detail": {"wind": True}}, SCHEMA)
    with pytest.raises(ValueError):
        validate_arguments({"city": "A"}, {**SCHEMA, "anyOf": []})
    with pytest.raises(ValueError):
        muse_tools([WEATHER, WEATHER])
