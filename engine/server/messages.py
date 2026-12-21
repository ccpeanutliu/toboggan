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
- `content` 是 None 時改成空字串；所有角色的 content 若是純文字 part 陣列（`{"type": "text", "text": "..."}`）皆以換行接成字串，不支援多模態或格式錯誤的 content 回 400。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from engine.server.protocol import APIError

log = logging.getLogger(__name__)


def _normalize_content(content: Any, idx: int) -> str:
    """把純文字 content（None、字串或 text part 陣列）整理成字串；不合法或多模態一律回 400。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for j, part in enumerate(content):
            if not isinstance(part, dict):
                raise APIError(f"messages[{idx}].content[{j}] must be an object.", param="messages")
            part_type = part.get("type")
            if part_type != "text":
                raise APIError(
                    f"messages[{idx}].content[{j}] only supports type 'text' (got {part_type!r}).",
                    param="messages",
                )
            text = part.get("text")
            if not isinstance(text, str):
                raise APIError(
                    f"messages[{idx}].content[{j}].text must be a string.", param="messages"
                )
            texts.append(text)
        return "\n".join(texts)
    raise APIError(
        f"messages[{idx}].content must be a string, a list of text parts, or null.",
        param="messages",
    )


def normalize_messages(messages: list[Any]) -> list[dict]:
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise APIError(
                f"messages[{i}] must be an object with a string `role`.", param="messages"
            )
        m = dict(m)
        role = m["role"]
        m["content"] = _normalize_content(m.get("content"), i)
        if role == "assistant":
            reasoning = m.get("reasoning", m.get("reasoning_content"))
            if reasoning is not None:
                m["reasoning"] = m["reasoning_content"] = reasoning
            if "tool_calls" in m:
                if m["tool_calls"] is None or m["tool_calls"] == []:
                    m.pop("tool_calls")
                else:
                    m["tool_calls"] = [_tool_call(item) for item in m["tool_calls"]]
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
