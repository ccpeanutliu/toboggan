# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# 依 vLLM v0.35.0 的 vllm/v1/engine/detokenizer.py 改寫（見 THIRD_PARTY.md）：
# - `decode_stream_seed` 移植自 `get_decode_stream_seed`（36-68 行）。
# - `check_stop_strings` 移植自同名函式（371-423 行）。
# - `OutputProcessor` 對應 `BaseIncrementalDetokenizer.update`、`get_next_output_text` 與
#   `FastIncrementalDetokenizer`（DecodeStream），只保留本引擎用到的部分（沒有 min_tokens、
#   include_stop_str_in_output、spaces_between_special_tokens=False）。
"""把 engine 產生的 token 變成文字：逐 token detokenize，並處理 stop 字串。

- 用 tokenizers 的 `DecodeStream`，並用 prompt 結尾幾個 token 先 prime，第一個 token 的文字才和整段 decode 一致。
- 一個 token 拼不出完整 UTF-8 字元時先不輸出；結束時還沒拼完的 byte 直接丟掉（和 vLLM 相同）。
- 以 eos 或 stop token 結束時，最後那個 token 不 detokenize。
- 輸出裡出現 stop 字串時截斷（stop 字串本身不輸出），選最早「結束」的那個。串流時保留最後
  `最長 stop 字串長度 - 1` 個字元不送出，結束時再送出。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET = 5  # vllm/tokenizers/detokenizer_utils.py:59
_MAX_UTF8_SEED_EXTENSION = 3
_MAX_SEED_WINDOW = 256
INVALID_PREFIX_ERR_MSG = "Invalid prefix encountered"


def decode_stream_seed(tokenizer: Tokenizer, prompt_token_ids, skip_special_tokens: bool):
    """Return a prompt tail that primes a `DecodeStream` like the full prompt."""
    if not prompt_token_ids:
        return prompt_token_ids
    start = len(prompt_token_ids)
    min_start = max(0, start - _MAX_SEED_WINDOW)
    needed = INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET
    for _ in range(_MAX_UTF8_SEED_EXTENSION + 1):
        while start > min_start and needed > 0:
            start -= 1
            if tokenizer.decode([prompt_token_ids[start]], skip_special_tokens=skip_special_tokens):
                needed -= 1
        if needed > 0:
            break
        window = prompt_token_ids[start:]
        text = tokenizer.decode(window, skip_special_tokens=skip_special_tokens)
        if not text.endswith("�"):
            return window
        needed = 1
    return prompt_token_ids


def check_stop_strings(
    output_text: str,
    new_char_count: int,
    stop: list[str],
    include_in_output: bool,
) -> tuple[str, int] | None:
    """Check if any stop strings are matched and truncate sequence output text accordingly.

    Returns tuple (stop_string, offset) if matched or else None. offset is the length to which
    output_text should be truncated, or -1 for no truncation. The stop string that completes
    earliest in the text is selected; ties are broken by stop-list order.
    """
    if not new_char_count or not stop:
        return None

    best_stop_str: str | None = None
    best_stop_index = 0
    best_end = sys.maxsize
    for stop_str in stop:
        stop_string_len = len(stop_str)
        # Avoid searching already-searched text.
        stop_index = output_text.find(stop_str, 1 - new_char_count - stop_string_len)
        if stop_index == -1:
            continue

        # Prefer the stop string that completes earliest in the text.
        end = stop_index + stop_string_len
        if end < best_end:
            best_stop_str = stop_str
            best_stop_index = stop_index
            best_end = end

    if best_stop_str is None:
        return None

    if include_in_output:
        if best_end >= len(output_text):
            return best_stop_str, -1
        return best_stop_str, best_end

    # Truncate the output text to the beginning of the stop string.
    return best_stop_str, best_stop_index


@dataclass
class TextDelta:
    text: str  # 這次可以送出的新文字
    stopped_by: str | None = None  # 碰到的 stop 字串；None 表示沒碰到


class OutputProcessor:
    def __init__(
        self,
        tokenizer,
        stop: list[str] | None = None,
        prompt_ids: list[int] | None = None,
        skip_special_tokens: bool = True,
    ):
        """tokenizer：HF 的 fast tokenizer（engine.frontend.tokenizer.Tokenizer.hf）。"""
        self._tok: Tokenizer = tokenizer.backend_tokenizer
        self._skip = skip_special_tokens
        seed = (
            decode_stream_seed(self._tok, prompt_ids, skip_special_tokens) if prompt_ids else None
        )
        self._stream = DecodeStream(ids=seed, skip_special_tokens=skip_special_tokens)
        self.stop = list(stop or [])
        self._hold = max((len(s) for s in self.stop), default=1) - 1  # vLLM 的 stop_buffer_length
        self.text = ""  # 到目前為止的輸出文字（碰到 stop 字串時已截斷）
        self._sent = 0
        self.stopped_by: str | None = None

    def add_tokens(
        self, token_ids: list[int], final: bool = False, stop_terminated: bool = False
    ) -> TextDelta:
        """加入新 token，回傳可以送出的文字。

        final：request 結束，保留的尾巴一起送出。stop_terminated：以 eos 或 stop token 結束，最後一個 token 不輸出。
        """
        if self.stopped_by is None and token_ids:
            if stop_terminated:
                token_ids = token_ids[:-1]
            start = len(self.text)
            for t in token_ids:
                self.text += self._step(t)
            if self.stop:
                hit = check_stop_strings(self.text, len(self.text) - start, self.stop, False)
                if hit is not None:
                    self.stopped_by, cut = hit
                    if cut != -1:
                        self.text = self.text[:cut]
        if self.stopped_by is not None:
            final = True
        end = len(self.text) if final else max(self._sent, len(self.text) - self._hold)
        delta = self.text[self._sent : end]
        self._sent = end
        return TextDelta(delta, self.stopped_by)

    def _step(self, token_id: int) -> str:
        try:
            piece = self._stream.step(self._tok, token_id)
        except Exception as e:  # vLLM 的 _protected_step：DecodeStream 壞掉時重建
            if not str(e).startswith(INVALID_PREFIX_ERR_MSG):
                raise
            self._stream = DecodeStream(skip_special_tokens=self._skip)
            piece = self._stream.step(self._tok, token_id)
        return piece or ""
