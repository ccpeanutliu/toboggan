"""Qwen3 的 reasoning parser（vLLM `qwen3`）與 tool parser（vLLM `qwen3_coder`）。

行為照 vLLM v0.35.0 的 `vllm/parser/qwen3.py`（狀態與轉移表）和 `vllm/parser/engine/`（組合結果的規則），
但不是逐行移植：vLLM 把它寫成通用的 grammar engine（約 3000 行），這裡只寫 Qwen3 需要的部分。
規格整理與出處見 docs/devlog/2026-12-09-m3-openai-server.md。

狀態（和 vLLM 同名）：
    REASONING ─</think>─▶ CONTENT ─<tool_call>─▶ TOOL_PREAMBLE ─<function=─▶ TOOL_NAME ─>─▶ TOOL_ARGS
    REASONING ─<tool_call>─▶（隱含結束 reasoning）     TOOL_ARGS ─</function>─▶ TOOL_BETWEEN ─</tool_call>─▶ CONTENT
每個狀態只認轉移表裡有的標記，其他文字照所在狀態歸類（reasoning、content、函式名、參數原文；
TOOL_PREAMBLE 與 TOOL_BETWEEN 的文字丟掉）。

和 vLLM 已知的差異（都只影響串流時文字怎麼切，不影響非串流的結果）：
- tool call 在 `</function>` 時整個送出一次（vLLM 先送函式名，再逐段送參數）。vLLM 在沒送過 header 時也會送
  這種合併的 delta（parser_engine.py:1062-1102），所以格式相同。
- 有 tool 時，content 結尾的空白先不送，tool call 出現就丟掉；非串流的 content 另外會 strip 開頭空白，
  串流已經送出的開頭空白收不回來。
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field

from engine.server.schema_coerce import fix_arg_types

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_START = "<tool_call>"
TOOL_END = "</tool_call>"
FUNC_PREFIX = "<function="
FUNC_END = "</function>"
CLOSE_ANGLE = ">"

REASONING = "REASONING"
CONTENT = "CONTENT"
TOOL_PREAMBLE = "TOOL_PREAMBLE"
TOOL_NAME = "TOOL_NAME"
TOOL_ARGS = "TOOL_ARGS"
TOOL_BETWEEN = "TOOL_BETWEEN"

# vllm/parser/qwen3.py:52-57
_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>]*)>"
    r"(.*?)"
    r"(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))",
    re.DOTALL,
)


def _trim_wrapping_newlines(value: str) -> str:
    """Strip one leading and one trailing newline（vllm/parser/qwen3.py:62-68）。"""
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


def qwen3_arguments(raw_args: str) -> str:
    """`<parameter=k>v</parameter>...` → JSON 字串（vllm/parser/qwen3.py 的 `_qwen3_arg_converter`，partial=False）。"""
    params = {m.group(1): _trim_wrapping_newlines(m.group(2)) for m in _PARAM_RE.finditer(raw_args)}
    return json.dumps(params, ensure_ascii=False)


def new_tool_call_id() -> str:
    """vllm/renderers/chat_utils/tool_call.py：`chatcmpl-tool-<16 個 hex>`。"""
    return f"chatcmpl-tool-{secrets.token_hex(8)}"


@dataclass
class ToolCall:
    name: str
    arguments: str
    id: str = field(default_factory=new_tool_call_id)


@dataclass
class ParsedDelta:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.reasoning or self.content or self.tool_calls)


@dataclass
class ParsedOutput:
    reasoning: str | None
    content: str | None
    tool_calls: list[ToolCall]


class Qwen3OutputParser:
    """逐段餵入輸出文字，切出 reasoning、content、tool call。非串流時餵完全部再 `finish()`、讀 `result()`。

    reasoning：是否解析 `<think>`（有 --reasoning-parser，且 request 沒有明確 enable_thinking=false）。
    start_in_reasoning：一開始是不是在 reasoning 裡（看 prompt，見 `prompt_starts_in_reasoning`）。
    parse_tools：是否解析 tool call（有 tool parser 且 request 帶了 tools）。
    keep_tool_calls：解析出的 tool call 要不要回傳；tool_choice="none" 時解析但不回傳（vLLM 會把標記拿掉）。
    """

    def __init__(
        self,
        *,
        reasoning: bool,
        start_in_reasoning: bool,
        parse_tools: bool,
        keep_tool_calls: bool,
        tools: list[dict] | None = None,
    ):
        self.reasoning_enabled = reasoning
        self.parse_tools = parse_tools
        self.keep_tool_calls = keep_tool_calls and parse_tools
        self.tools = tools
        self.state = REASONING if (reasoning and start_in_reasoning) else CONTENT
        self._buf = ""
        self._name = ""
        self._args = ""
        self._reasoning: list[str] = []
        self._content_pre: list[str] = []  # 第一個 tool call 之前的 content
        self._content_post: list[str] = []  # 之後的（有 tool call 時丟掉）
        self._tool_started = False
        self.tool_calls: list[ToolCall] = []
        self._held_ws = ""  # 串流：content 結尾還沒送出的空白
        self._ws_before_call = ""  # tool call 開始時留著的空白；最後沒有 tool call 才送出
        self._finished = False

    # ---- 對外 ----

    def feed(self, text: str) -> ParsedDelta:
        self._buf += text
        return self._process(final=False)

    def finish(self) -> ParsedDelta:
        if self._finished:
            return ParsedDelta()
        self._finished = True
        delta = self._process(final=True)
        # 沒收尾的 tool call（被 max_tokens 或 stop 字串截斷）：有名稱就照樣回傳，arguments 只含已關閉的參數。
        # vLLM streaming_parser_engine.py:313-330 在 finish 時補發 TOOL_CALL_END，
        # parser_engine.py:1241-1273 把每個有名稱的 slot 變成 ToolCall（qwen3 不檢查名稱是否在 tools 裡）。
        if self.state in (TOOL_NAME, TOOL_ARGS):
            self._end_call(delta)
            self.state = CONTENT
        if not (self.keep_tool_calls and self.tool_calls):
            delta.content += self._ws_before_call + "".join(self._content_post) + self._held_ws
            self._ws_before_call = self._held_ws = ""
        return delta

    def result(self) -> ParsedOutput:
        reasoning = "".join(self._reasoning) or None
        calls = self.tool_calls if self.keep_tool_calls else []
        if calls:
            content = "".join(self._content_pre).strip() or None
        else:
            content = "".join(self._content_pre + self._content_post) or None
        return ParsedOutput(reasoning, content, list(calls))

    @property
    def in_reasoning(self) -> bool:
        return self.state == REASONING

    # ---- 內部 ----

    def _terminals(self) -> tuple[str, ...]:
        s = self.state
        think = (THINK_START, THINK_END) if self.reasoning_enabled else ()
        if s == REASONING:
            return (*think, TOOL_START)
        if s == CONTENT:
            out = (THINK_END,) if self.reasoning_enabled else ()
            if self.parse_tools:
                out += (TOOL_START, FUNC_PREFIX)
            return out
        if s == TOOL_PREAMBLE:
            return (TOOL_END, FUNC_PREFIX)
        if s == TOOL_NAME:
            return (CLOSE_ANGLE, FUNC_END, TOOL_END, TOOL_START, FUNC_PREFIX)
        if s == TOOL_ARGS:
            return (FUNC_END, FUNC_PREFIX)
        return (TOOL_END, TOOL_START, FUNC_PREFIX)  # TOOL_BETWEEN

    def _process(self, final: bool) -> ParsedDelta:
        delta = ParsedDelta()
        while True:
            terms = self._terminals()
            pos, term = _find_first(self._buf, terms)
            if term is None:
                end = (
                    len(self._buf) if final else len(self._buf) - _partial_suffix(self._buf, terms)
                )
                self._text(self._buf[:end], delta)
                self._buf = self._buf[end:]
                break
            self._text(self._buf[:pos], delta)
            self._buf = self._buf[pos + len(term) :]
            self._transition(term, delta)
        return delta

    def _text(self, text: str, delta: ParsedDelta) -> None:
        if not text:
            return
        s = self.state
        if s == REASONING:
            self._reasoning.append(text)
            delta.reasoning += text
        elif s == CONTENT:
            if self._tool_started and self.keep_tool_calls:
                self._content_post.append(text)  # 有沒有 tool call 要到最後才知道
                return
            self._content_pre.append(text)
            if self.keep_tool_calls:
                text = self._held_ws + text
                body = text.rstrip()
                self._held_ws = text[len(body) :]
                delta.content += body
            else:
                delta.content += text
        elif s == TOOL_NAME:
            self._name += text
        elif s == TOOL_ARGS:
            self._args += text
        # TOOL_PREAMBLE、TOOL_BETWEEN 的文字丟掉

    def _transition(self, term: str, delta: ParsedDelta) -> None:
        s = self.state
        if s == REASONING:
            if term == THINK_START:
                return  # 吞掉開頭的 <think>
            if term == THINK_END:
                self.state = CONTENT
                return
            # <tool_call>：隱含結束 reasoning
            if self.parse_tools:
                self._start_call()
                self.state = TOOL_PREAMBLE
            else:
                self.state = CONTENT  # 沒有 tool parser：標記當成 content 文字
                self._text(term, delta)
            return
        if s == CONTENT:
            if term == THINK_END:
                return  # 重複的 </think> 丟掉
            self._start_call()
            self.state = TOOL_PREAMBLE if term == TOOL_START else TOOL_NAME
            return
        if s == TOOL_PREAMBLE:
            self.state = CONTENT if term == TOOL_END else TOOL_NAME
            return
        if s == TOOL_NAME:
            if term == CLOSE_ANGLE:
                self.state = TOOL_ARGS
                return
            self._end_call(delta)
            if term == FUNC_END:
                self.state = TOOL_BETWEEN
            elif term == TOOL_END:
                self.state = CONTENT
            elif term == TOOL_START:
                self._start_call()
                self.state = TOOL_PREAMBLE
            else:  # FUNC_PREFIX
                self._start_call()
                self.state = TOOL_NAME
            return
        if s == TOOL_ARGS:
            self._end_call(delta)
            if term == FUNC_END:
                self.state = TOOL_BETWEEN
            else:  # FUNC_PREFIX
                self._start_call()
                self.state = TOOL_NAME
            return
        # TOOL_BETWEEN
        if term == TOOL_END:
            self.state = CONTENT
        else:
            self._start_call()
            self.state = TOOL_PREAMBLE if term == TOOL_START else TOOL_NAME

    def _start_call(self) -> None:
        if not self._tool_started:
            self._tool_started = True
            self._ws_before_call, self._held_ws = self._held_ws, ""  # tool call 前的空白先不送
        self._name = ""
        self._args = ""

    def _end_call(self, delta: ParsedDelta) -> None:
        name = self._name.strip()
        args, self._name, self._args = self._args, "", ""
        if not name:  # vLLM `_accept_tool_name`：名稱不能是空的（不檢查是否在 tools 裡）
            return
        call = ToolCall(name, fix_arg_types(qwen3_arguments(args), name, self.tools))
        self.tool_calls.append(call)
        if self.keep_tool_calls:
            delta.tool_calls.append(call)


def _find_first(buf: str, terms: tuple[str, ...]) -> tuple[int, str | None]:
    best, best_term = len(buf) + 1, None
    for t in terms:
        i = buf.find(t)
        if i != -1 and (i < best or (i == best and len(t) > len(best_term or ""))):
            best, best_term = i, t
    return best, best_term


def _partial_suffix(buf: str, terms: tuple[str, ...]) -> int:
    """buf 結尾有多長可能是某個標記的開頭（串流時要先留著）。"""
    longest = 0
    for t in terms:
        for k in range(min(len(t) - 1, len(buf)), longest, -1):
            if t.startswith(buf[-k:]):
                longest = k
                break
    return longest


def prompt_starts_in_reasoning(prompt_ids: list[int], ids: dict[str, int | None]) -> bool:
    """vLLM 依 prompt 決定起始狀態（parser_engine.py:279-289、755-785）：prompt 裡最後出現的
    `<think>`、`</think>`、turn 邊界（`<|im_start|>`、`<|im_end|>`）如果是 `</think>`，模型輸出從 content 開始。

    Qwen3.5 的 chat template 在關掉 thinking 時會在 prompt 結尾放 `<think>\\n\\n</think>\\n\\n`。
    """
    want = {
        ids.get(k)
        for k in ("think_start", "think_end", "im_start", "im_end")
        if ids.get(k) is not None
    }
    for t in reversed(prompt_ids):
        if t in want:
            return t != ids.get("think_end")
    return True
