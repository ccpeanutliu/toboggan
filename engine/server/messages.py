# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# 依 vLLM v0.35.0 的 vllm/renderers/chat_utils/chat_message.py 改寫（見 THIRD_PARTY.md）：
# `parse_chat_message_content`（610-709 行）裡和純文字有關的部分，與 `_postprocess_messages`（711-783 行）。
# 影像、prompt_embeds、refusal 等本引擎不支援的部分沒有移植。
"""送進 chat template 之前整理 OpenAI 格式的 messages。

- assistant 的 `tool_calls[].function.arguments` 從 JSON 字串轉成 dict（chat template 要 mapping）；
  不是合法 JSON 或不是物件時改成 `{}`，對話才能繼續（vLLM 的做法）。空的 `tool_calls` 拿掉。
- assistant 的 `reasoning` 同時放到 `reasoning_content`（Qwen 的 template 讀後者）；只有 `reasoning_content` 時也接受。
- `content` 是 None 時改成空字串；tool 訊息的 content 是文字 part 陣列時接成字串（以換行分隔）。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from engine.server.protocol import APIError

log = logging.getLogger(__name__)


def normalize_messages(messages: list[Any]) -> list[dict]:
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise APIError(
                f"messages[{i}] must be an object with a string `role`.", param="messages"
            )
        m = dict(m)
        role = m["role"]
        if m.get("content") is None:
            m["content"] = ""
        if role == "assistant":
            reasoning = m.get("reasoning", m.get("reasoning_content"))
            if reasoning is not None:
                m["reasoning"] = m["reasoning_content"] = reasoning
            if "tool_calls" in m:
                if m["tool_calls"] is None or m["tool_calls"] == []:
                    m.pop("tool_calls")
                else:
                    m["tool_calls"] = [_tool_call(item) for item in m["tool_calls"]]
        elif role == "tool" and isinstance(m["content"], list):
            parts = m["content"]
            if all(isinstance(p, dict) and p.get("type") == "text" for p in parts):
                m["content"] = "\n".join(p.get("text", "") for p in parts)
        out.append(m)
    return out


def _tool_call(item: Any) -> dict:
    if not isinstance(item, dict):
        raise APIError("assistant tool_calls entries must be objects.", param="tool_calls")
    function = item.get("function")
    if item.get("type", "function") != "function" or not isinstance(function, dict):
        raise APIError(
            "chat completions only support assistant tool_calls of type 'function'.",
            param="tool_calls",
        )
    function = dict(function)
    content = function.get("arguments")
    if not content:
        function["arguments"] = {}
    elif not isinstance(content, dict):
        parsed = content
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                log.warning(
                    "Tool call has arguments that are not valid JSON (%d chars); coercing to {}",
                    len(content),
                )
                parsed = None
        if not isinstance(parsed, dict):
            if parsed is not None:
                log.warning(
                    "Tool call arguments decoded to %s, not a JSON object; coercing to {}",
                    type(parsed).__name__,
                )
            parsed = {}
        function["arguments"] = parsed
    return {**item, "function": function}
