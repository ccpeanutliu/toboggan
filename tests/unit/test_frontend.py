"""Frontend 送進模型的 token id 必須和 golden 完全相同。"""

from __future__ import annotations

from engine.frontend.tokenizer import Tokenizer
from tests.conftest import THINKING
from tools.golden.generate import encode, load_tokenizer
from tools.golden.prompts import PROMPTS


def test_frontend_ids_equal_golden_ids_for_all_prompts(tiny_qwen3_8):
    tok = Tokenizer(tiny_qwen3_8)
    golden_tok = load_tokenizer(str(tiny_qwen3_8), {})
    for p in PROMPTS:
        expected = encode(p, golden_tok, THINKING)[0].tolist()
        if p.kind == "raw":
            got = tok.encode(p.text)
        else:
            got = tok.apply_chat_template(p.messages, tools=p.tools, **THINKING[p.thinking])
        assert got == expected, p.id
    text = tok.render_chat([{"role": "user", "content": "hi"}], enable_thinking=False)
    # tiny template 的 {%- 會吃掉前面的換行
    assert text.endswith("<|im_start|>assistant<think>\n\n</think>")
    assert tok.decode(tok.encode("hello world")) == "hello world"
