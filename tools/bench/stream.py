"""逐行驗證 /v1/completions 單一 choice 的串流回應。

輸入是依 SSE 換行規則切開的文字行（含事件之間的空行），一次一行，不保留整段串流。
格式依本引擎與 vLLM 的 completion 串流（engine/server/app.py 的 `_completion_stream`，
移植自 vllm/entrypoints/openai/completion/serving.py）：

- 每個事件只有一行 `data: <json>`，後面接一個空行。以 `data: [DONE]` 加空行結束。
- 帶 choices 的事件恰好一個 choice（index 0），`text` 可以是空字串：隨機輸入加 ignore_eos 時，
  特殊 token 或不完整的 UTF-8 byte 會產生空文字，但 token 確實生成了。開 MTP 時一個 chunk
  可能帶多個 token，所以 token 數只看 usage，不數 chunk。
- 最後一個 choice 帶 finish_reason。usage 可以在最後的 choice 事件上（continuous_usage_stats），
  也可以是之後 `choices: []` 的獨立事件（include_usage）。

`feed` 對帶 choice 的 data 行回傳該 choice 的 text，其他行回 None；呼叫端可據此記錄時間。
任何不合格式的情況都丟 ValueError，訊息說明原因與出問題的資料片段。
"""

from __future__ import annotations

import json

from tools.common.sse import DONE, parse_data_line

# completion 串流正常結束的原因。error、abort 或其他值都代表 request 沒有正常完成。
NORMAL_FINISH_REASONS = frozenset({"stop", "length"})
_SNIPPET = 200


def _snippet(data: str) -> str:
    return data if len(data) <= _SNIPPET else data[:_SNIPPET] + "…"


def _reject_constant(value: str) -> None:
    # json.loads 預設接受 JSON 規格以外的 NaN、Infinity。
    raise ValueError(f"JSON 含有非標準常數 {value}")


def _count(usage: dict, key: str, data: str, *, positive: bool) -> int:
    value = usage.get(key)
    # bool 是 int 的子類別，要先排除
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"usage.{key} 必須是整數，收到 {value!r}：{_snippet(data)}")
    if value < 0 or (positive and value == 0):
        bound = "正整數" if positive else "非負整數"
        raise ValueError(f"usage.{key} 必須是{bound}，收到 {value}：{_snippet(data)}")
    return value


class CompletionStream:
    """單一 /v1/completions 串流 request 的狀態機。每個 request 建一個新的實例。"""

    def __init__(self) -> None:
        self._pending = False  # 已收到 data 行，還沒看到結束事件的空行
        self._done = False  # 收到 [DONE]
        self._done_terminated = False  # [DONE] 之後的空行
        self._finished = False  # 收到 finish_reason
        self._closed = False  # 已呼叫 finish()
        self._choices = 0
        self._usage_events = 0  # choices 為空的獨立 usage 事件
        self._prompt_tokens: int | None = None
        self._completion_tokens: int | None = None
        self._final_usage = False  # usage 出現在結束的 choice 上或之後

    @property
    def choices(self) -> int:
        """目前收到幾個帶 choice 的事件（含空文字）。"""
        return self._choices

    @property
    def done(self) -> bool:
        return self._done_terminated

    def feed(self, line: str) -> str | None:
        if self._closed:
            raise ValueError("串流已經結束，不能再送入資料")
        if line == "":
            if self._done:
                if self._done_terminated:
                    return None  # [DONE] 事件之後多餘的空行不影響內容
                self._done_terminated = True
            self._pending = False
            return None
        if line.startswith(":"):
            return None  # SSE 註解，常用來 keep-alive
        if line.startswith("event:"):
            name = line[6:].strip()
            if name == "error":
                raise ValueError("收到 SSE error 事件")
            raise ValueError(f"不支援的 SSE 事件類型：{_snippet(name)!r}")
        data = parse_data_line(line)
        if data is None:
            raise ValueError(f"無法辨識的 SSE 行：{_snippet(line)!r}")
        if self._pending:
            raise ValueError(f"上一個事件沒有以空行結束就收到新的 data 行：{_snippet(data)}")
        if self._done:
            if data == DONE:
                raise ValueError("重複收到 [DONE]")
            raise ValueError(f"[DONE] 之後還有資料：{_snippet(data)}")
        self._pending = True
        if data == DONE:
            self._done = True
            return None
        return self._event(data)

    def _event(self, data: str) -> str | None:
        try:
            event = json.loads(data, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ValueError(f"SSE 事件不是合法 JSON（{exc}）：{_snippet(data)}") from None
        if not isinstance(event, dict):
            raise ValueError(f"SSE 事件必須是 JSON 物件：{_snippet(data)}")
        if (
            event.get("error") is not None
            or event.get("object") == "error"
            or event.get("type") == "error"
        ):
            # 串流中途出錯時狀態碼已經是 200，錯誤放在事件裡
            raise ValueError(f"串流中收到錯誤事件：{_snippet(data)}")
        if "choices" not in event:
            raise ValueError(f"SSE 事件缺少 choices：{_snippet(data)}")
        choices = event["choices"]
        if not isinstance(choices, list):
            raise ValueError(f"choices 必須是陣列：{_snippet(data)}")
        usage = event.get("usage")
        if not choices:
            if usage is None:
                raise ValueError(f"choices 為空的事件沒有 usage：{_snippet(data)}")
            if not self._finished:
                raise ValueError(f"收到 finish_reason 之前出現獨立的 usage 事件：{_snippet(data)}")
            self._usage_events += 1
            if self._usage_events > 1:
                raise ValueError(f"重複收到獨立的 usage 事件：{_snippet(data)}")
            self._record_usage(usage, data, final=True)
            return None
        if len(choices) != 1:
            raise ValueError(f"只支援單一 choice，收到 {len(choices)} 個：{_snippet(data)}")
        if self._finished:
            raise ValueError(f"finish_reason 之後還有 choice：{_snippet(data)}")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError(f"choice 必須是 JSON 物件：{_snippet(data)}")
        index = choice.get("index", 0)
        if isinstance(index, bool) or not isinstance(index, int) or index != 0:
            raise ValueError(f"choice index 必須是 0，收到 {index!r}：{_snippet(data)}")
        text = choice.get("text")
        if not isinstance(text, str):
            raise ValueError(f"choice 缺少字串 text：{_snippet(data)}")
        reason = choice.get("finish_reason")
        if reason is not None:
            if not isinstance(reason, str) or reason not in NORMAL_FINISH_REASONS:
                raise ValueError(f"finish_reason 異常：{reason!r}：{_snippet(data)}")
            self._finished = True
        self._choices += 1
        if usage is not None:
            self._record_usage(usage, data, final=self._finished)
        return text

    def _record_usage(self, usage: object, data: str, *, final: bool) -> None:
        if not isinstance(usage, dict):
            raise ValueError(f"usage 必須是 JSON 物件：{_snippet(data)}")
        prompt = _count(usage, "prompt_tokens", data, positive=True)
        completion = _count(usage, "completion_tokens", data, positive=final)
        if "total_tokens" in usage:
            total = _count(usage, "total_tokens", data, positive=True)
            if total != prompt + completion:
                raise ValueError(
                    f"usage.total_tokens={total} 不等於 prompt_tokens + completion_tokens"
                    f"={prompt + completion}：{_snippet(data)}"
                )
        if self._prompt_tokens is not None and prompt != self._prompt_tokens:
            raise ValueError(
                f"usage.prompt_tokens 前後不一致：{self._prompt_tokens} → {prompt}：{_snippet(data)}"
            )
        if self._completion_tokens is not None and completion < self._completion_tokens:
            raise ValueError(
                f"usage.completion_tokens 變少：{self._completion_tokens} → {completion}："
                f"{_snippet(data)}"
            )
        if self._final_usage and self._completion_tokens != completion:
            raise ValueError("兩次最終 usage.completion_tokens 不一致")
        self._prompt_tokens, self._completion_tokens = prompt, completion
        self._final_usage = self._final_usage or final

    def finish(self) -> tuple[int, int]:
        """串流讀完（EOF）時呼叫，回傳 (prompt_tokens, completion_tokens)。"""
        if self._closed:
            raise ValueError("finish() 只能呼叫一次")
        self._closed = True
        if not self._done:
            raise ValueError("串流沒有以 [DONE] 結束")
        if not self._done_terminated:
            raise ValueError("[DONE] 事件沒有以空行結束，串流可能被截斷")
        if self._choices == 0:
            raise ValueError("串流沒有任何輸出 choice")
        if not self._finished:
            raise ValueError("串流沒有 finish_reason")
        if not self._final_usage or self._prompt_tokens is None:
            raise ValueError("串流結束時沒有收到最終 usage（需要 stream_options.include_usage）")
        assert self._completion_tokens is not None
        return self._prompt_tokens, self._completion_tokens
