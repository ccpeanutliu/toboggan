"""用戶端觀測的時間。首個 choice 可能沒有文字，無法由 SSE 推知伺服器產生首個 token 的時間。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StreamTiming:
    """追蹤單次串流請求的時間戳與計數，不保留任何文字或事件內容。"""

    started: float
    first_choice: float | None = field(default=None, init=False)
    last_choice: float | None = field(default=None, init=False)
    first_text: float | None = field(default=None, init=False)
    chunks: int = field(default=0, init=False)
    empty_chunks: int = field(default=0, init=False)

    def observe(self, text: str, now: float) -> None:
        """記錄單一 choice 到達，包含 ``text`` 為空字串的情況。"""
        if self.first_choice is None:
            self.first_choice = now
        self.last_choice = now
        self.chunks += 1
        if text:
            if self.first_text is None:
                self.first_text = now
        else:
            self.empty_chunks += 1

    def metrics(
        self,
        completion_tokens: int | None,
        ended: float,
    ) -> dict[str, float | int | None]:
        """計算可觀測計時指標與 chunk 計數。"""
        ttft_s = self.first_choice - self.started if self.first_choice is not None else None
        first_text_s = self.first_text - self.started if self.first_text is not None else None
        if (
            self.chunks >= 2
            and self.first_choice is not None
            and self.last_choice is not None
            and self.last_choice > self.first_choice
            and completion_tokens is not None
            and completion_tokens >= 2
        ):
            tpot_s: float | None = (self.last_choice - self.first_choice) / (completion_tokens - 1)
        else:
            tpot_s = None
        return {
            "ttft_s": ttft_s,
            "first_text_s": first_text_s,
            "tpot_s": tpot_s,
            "e2e_s": ended - self.started,
            "chunks": self.chunks,
            "empty_chunks": self.empty_chunks,
        }
