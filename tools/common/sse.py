"""OpenAI 風格的 SSE：每個事件一行 `data: <json>`，以 `data: [DONE]` 結束。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

DONE = "[DONE]"


def parse_data_line(line: str) -> str | None:
    """回傳 `data:` 後面的內容；不是 data 行（空行、註解、其他欄位）回 None。"""
    if not line.startswith("data:"):
        return None
    return line[5:].strip()


def iter_data(lines: Iterator[str]) -> Iterator[str]:
    for line in lines:
        if (data := parse_data_line(line)) is not None:
            yield data


async def aiter_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    async for line in lines:
        if (data := parse_data_line(line)) is not None:
            yield data
