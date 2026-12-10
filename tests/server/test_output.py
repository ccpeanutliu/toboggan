"""OutputProcessor：逐 token detokenize 與 stop 字串。"""

from __future__ import annotations

import pytest

from engine.frontend.tokenizer import Tokenizer
from engine.server.output import OutputProcessor


@pytest.fixture(scope="module")
def tok(tiny_qwen3_8):
    return Tokenizer(tiny_qwen3_8)


TEXTS = [
    "What's the weather in Taipei? 台北天氣如何？",
    "<think>\nhmm</think>\n\nanswer <tool_call>\n<function=f>\n</function>\n</tool_call>",
    "emoji 🌧️ and 中文字",
]


@pytest.mark.parametrize("text", TEXTS)
def test_streamed_text_equals_full_decode(tok, text):
    ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
    p = OutputProcessor(tok.hf)
    pieces = [p.add_tokens([i]).text for i in ids]
    assert "".join(pieces) == tok.decode(ids, skip_special_tokens=True) == p.text
    assert "<think>" in p.text or "<think>" not in text  # 一般 added token 不會被拿掉


def test_stop_string_truncates_and_is_held_back(tok):
    text = "one two STOP three"
    ids = tok.encode(text, add_special_tokens=False)
    p = OutputProcessor(tok.hf, stop=["STOP", "xyz"])
    sent = ""
    for i in ids:
        d = p.add_tokens([i])
        sent += d.text
        assert "ST" not in sent  # stop 字串的開頭不會先送出
        if d.stopped_by:
            break
    assert d.stopped_by == "STOP"
    assert sent == "one two " == p.text
    assert p.add_tokens(ids[-1:]).text == ""  # 停了之後不再輸出


def test_held_back_tail_is_released_at_the_end(tok):
    ids = tok.encode("abc xy", add_special_tokens=False)
    p = OutputProcessor(tok.hf, stop=["xyz"])
    sent = "".join(p.add_tokens([i]).text for i in ids)
    assert sent == "abc "  # "xy" 可能是 stop 字串的開頭，先留著
    assert p.add_tokens([], final=True).text == "xy"
