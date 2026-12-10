"""Tokenizer 與 chat template。

直接使用 transformers 的 tokenizer 與 `apply_chat_template`，不自己重寫：HF 5.27.0 的 chat template 除了 jinja
環境的設定，還會處理使用者文字裡出現的控制 token（`mark_control_tokens`），自己重寫很容易在這些細節上和
golden 不一致。transformers 本來就是 pin 住的依賴。

規則（計畫第 10 節）：只讀本機檔案，不執行 hub 上的程式碼（`trust_remote_code=False`）。Qwen4 的 tokenizer
需要 remote code，屆時（M5）要另外處理，見 docs/open-questions.md。
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path


class Tokenizer:
    def __init__(self, path: str | Path):
        from transformers import AutoTokenizer

        self.path = Path(path)
        self._tok = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )

    @property
    def hf(self):
        """底下的 HF fast tokenizer（detokenize 要用它的 backend_tokenizer）。"""
        return self._tok

    @property
    def eos_token_id(self) -> int | None:
        return self._tok.eos_token_id

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """一般文字（/v1/completions 的 prompt）。add_special_tokens 和 HF `tokenizer(text)` 的預設相同。"""
        return list(self._tok(text, add_special_tokens=add_special_tokens)["input_ids"])

    def apply_chat_template(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict] | None = None,
        add_generation_prompt: bool = True,
        **template_kwargs,
    ) -> list[int]:
        """直接回傳 token id（tokenize=True）。先 render 成字串再 tokenize 不一定得到相同的 id。"""
        kwargs = copy.deepcopy(template_kwargs)
        if tools is not None:
            kwargs["tools"] = copy.deepcopy(list(tools))
        encoded = self._tok.apply_chat_template(
            copy.deepcopy(list(messages)),
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=True,
            **kwargs,
        )
        return list(encoded["input_ids"])

    def render_chat(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict] | None = None,
        add_generation_prompt: bool = True,
        **template_kwargs,
    ) -> str:
        """只 render 成字串，給除錯與 fixture 比對用；送進模型的 id 要用 apply_chat_template。"""
        kwargs = copy.deepcopy(template_kwargs)
        if tools is not None:
            kwargs["tools"] = copy.deepcopy(list(tools))
        return self._tok.apply_chat_template(
            copy.deepcopy(list(messages)),
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **kwargs,
        )

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)
