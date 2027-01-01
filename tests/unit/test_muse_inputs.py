"""無權重環境驗證輸入探針的失敗條件。正式摘要由離線 preflight 重跑實際分詞器。"""

import json
from types import SimpleNamespace

import pytest
from jinja2.exceptions import TemplateError

from tools import muse_inputs as probe


class SampleTokenizer:
    hf = SimpleNamespace(bos_token_id=200000, eos_token_id=200001, pad_token_id=200018)
    vocab_size = 202048

    def encode(self, text, add_special_tokens=True):
        if not add_special_tokens:
            return [probe._CONTROLS[text]]
        assert text == "Hello"
        return [200000, 19873]

    def apply_chat_template(self, messages, tools=None, **kwargs):
        assert kwargs["current_date"] == "2027-01-01"
        if kwargs["reasoning_effort"] == "off":
            raise TemplateError("Unsupported reasoning_effort")
        assert kwargs["reasoning_effort"] == "low"
        if messages[0]["role"] == "tool":
            raise TemplateError("tool message has no name")
        if messages[-1]["role"] == "tool":
            call = messages[1]["tool_calls"][0]
            if isinstance(call["function"]["arguments"], str):
                raise TemplateError("arguments to be a dict")
            assert tools[0]["function"]["name"] == "get_weather"
            assert call["id"] == messages[-1]["tool_call_id"]
        return [200000, 19873]


@pytest.fixture
def sample(monkeypatch, tmp_path):
    tok = SampleTokenizer()
    monkeypatch.setattr(probe, "Tokenizer", lambda root: tok)
    # 只借用 Hello 的兩個編號來測試判定邏輯，不在 Git 保存 Meta 分詞器。
    for name in probe._EXPECTED:
        monkeypatch.setitem(probe._EXPECTED, name, probe._EXPECTED["raw_one_word"])
    text = {"vocab_size": tok.vocab_size, **vars(tok.hf)}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    (tmp_path / "generation_config.json").write_text(
        json.dumps({**vars(tok.hf), "eos_token_id": [200001, 200008]})
    )
    return tok


def test_probes_are_repeatable_and_keep_tool_arguments_intact(sample, tmp_path):
    result = probe.probe_inputs(tmp_path)
    assert result == probe.probe_inputs(tmp_path)
    assert set(result["prompts"]) == {
        "raw_one_word",
        "chat_zh",
        "chat_multiturn",
        "chat_tool_result",
    }
    assert result["stop_ids"] == [200001, 200008]
    assert result["control_ids"]["<|eom|>"] not in result["stop_ids"]
    assert result["rejected"] == ["string_arguments", "missing_tool_name", "unsupported_effort"]


@pytest.mark.parametrize("stops", [200001, [200001], [200001, 200007, 200008]])
def test_generation_must_stop_on_eot_but_continue_after_eom(sample, tmp_path, stops):
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "eos_token_id": stops}))
    with pytest.raises(ValueError, match="generation_config"):
        probe.probe_inputs(tmp_path)


def test_same_length_different_ids_fail(sample, tmp_path):
    sample.apply_chat_template = lambda *args, **kwargs: [200000, 19874]
    with pytest.raises(ValueError, match="chat_zh"):
        probe.probe_inputs(tmp_path)


def test_split_control_marker_fails(sample, tmp_path):
    sample.encode = lambda *args, **kwargs: [200000, 200001]
    with pytest.raises(ValueError, match="控制編號"):
        probe.probe_inputs(tmp_path)


def test_negative_probe_must_fail_for_the_right_reason(sample, tmp_path):
    def wrong_reason(*args, **kwargs):
        if "tools" not in kwargs:
            raise TemplateError("unrelated rendering failure")
        return [200000, 19873]

    sample.apply_chat_template = wrong_reason
    with pytest.raises(ValueError, match="string_arguments"):
        probe.probe_inputs(tmp_path)


def test_accepting_invalid_input_fails(sample, tmp_path):
    sample.apply_chat_template = lambda *args, **kwargs: [200000, 19873]
    with pytest.raises(ValueError, match="意外接受"):
        probe.probe_inputs(tmp_path)
