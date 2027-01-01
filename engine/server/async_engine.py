"""在另一條 thread 跑 LLMEngine，讓 asyncio 的 API 層送 request、收 token、取消（計畫第 4 節）。

- `submit()` 回傳 `RequestStream`，用 `async for` 收每一步新產生的 token。
- 還沒結束的 request（waiting 加 running）到 `max_queued` 時 `submit()` 丟 `EngineOverloaded`（API 回 503，計畫第 10 節）。
  計數方式和 vLLM 的 `max_num_queued_reqs` 相同（vllm/v1/engine/async_llm.py:340-380）。
- `abort()` 在下一個 engine step 之前生效：block 與 slot 在一個 step 內歸還（計畫第 10 節的取消）。
- engine thread 出現例外時整個 engine 停下來，所有 request 以錯誤結束，`healthy` 變成 False。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from dataclasses import dataclass, field, replace
from time import monotonic

import torch

from engine.core.engine import LLMEngine
from engine.core.sequence import SamplingParams, Sequence

log = logging.getLogger(__name__)

# 連續幾個非空推理 step 全部失敗後，readiness（healthy）轉為 False
UNHEALTHY_CONSECUTIVE_STEP_FAILURES = 3


class EngineOverloaded(RuntimeError):
    pass


class EngineDead(RuntimeError):
    pass


@dataclass
class StepUpdate:
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_output_tokens: int
    error: BaseException | None = None


@dataclass
class RequestTimes:
    arrival: float = field(default_factory=lambda: monotonic())
    first_scheduled: float | None = None
    first_token: float | None = None
    finished: float | None = None
    token_times: list[float] = field(
        default_factory=list
    )  # 每個 output token 送出的時間（算 inter-token latency）


class RequestStream:
    def __init__(self, engine: AsyncEngine, seq: Sequence):
        self._engine = engine
        self.seq = seq
        self.queue: asyncio.Queue[StepUpdate] = asyncio.Queue()
        self.times = RequestTimes()
        self.sent = 0
        self.done = False

    @property
    def request_id(self) -> int:
        return self.seq.seq_id

    def __aiter__(self):
        return self

    async def __anext__(self) -> StepUpdate:
        if self.done:
            raise StopAsyncIteration
        update = await self.queue.get()
        if update.finished:
            self.done = True
        return update

    def abort(self) -> None:
        if not self.done:
            self._engine.abort(self)


class AsyncEngine:
    def __init__(self, engine: LLMEngine, max_queued: int = 512):
        self.engine = engine
        self.max_queued = max_queued
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending_add: deque[RequestStream] = deque()
        self._pending_abort: deque[RequestStream] = deque()
        self._active: dict[int, RequestStream] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop = False
        self._closed = False  # engine thread 已經不再收新 request（在鎖內設定與檢查）
        self._consecutive_step_failures = 0  # 僅由 engine thread 更新
        self.error: BaseException | None = None

    # ---- 生命週期 ----

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop or asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._run, name="engine-loop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def healthy(self) -> bool:
        return (
            self.error is None
            and self._thread is not None
            and self._thread.is_alive()
            and self._consecutive_step_failures < UNHEALTHY_CONSECUTIVE_STEP_FAILURES
        )

    # ---- 給 API 層 ----

    # 只有 engine thread 會改 engine；這兩個讀數不加鎖（CPython 讀 len 是原子的，數字晚一步也無妨）
    def num_waiting(self) -> int:
        return len(self._pending_add) + len(self.engine.scheduler.waiting)

    def num_running(self) -> int:
        return len(self.engine.scheduler.running)

    def num_unfinished(self) -> int:
        return len(self._pending_add) + len(self._active)

    def stats(self):
        """給 /metrics。數字由 engine thread 寫、這裡不加鎖讀，晚一步無妨。"""
        from engine.cache.prefix import PrefixStats
        from engine.server.metrics import EngineStats

        cm = self.engine.cache
        prefix = cm.prefix
        # Read scalars only. The engine thread can publish or evict while we scrape.
        return EngineStats(
            prefix=replace(prefix.stats) if prefix is not None else PrefixStats(),
            prefix_entries=len(prefix) if prefix is not None else 0,
            prefix_max_entries=prefix.max_entries if prefix is not None else 0,
            prefix_interval=prefix.interval if prefix is not None else 0,
            prefix_state_bytes=prefix.state_bytes if prefix is not None else 0,
            running=self.num_running(),
            waiting=self.num_waiting(),
            kv_usage=1.0 - cm.num_free_blocks / cm.num_blocks if cm.num_blocks else 0.0,
            state_slot_usage=1.0 - cm.num_free_slots / cm.num_slots if cm.num_slots else 0.0,
            preemptions=self.engine.scheduler.num_preemptions,
        )

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> RequestStream:
        if self.error is not None:
            raise EngineDead(f"engine 已經停止：{self.error!r}")
        seq = Sequence(prompt_ids, params)
        if params.seed is not None:
            seq.generator = torch.Generator(device=self.engine.model.device).manual_seed(
                params.seed
            )
        stream = RequestStream(self, seq)
        with self._lock:
            # engine thread 結束前會在鎖內設 _closed 並收走 pending；這裡也在鎖內檢查，
            # 才不會有 request 在 thread 收完之後才放進 pending、永遠沒人處理
            if self._closed:
                raise EngineDead(f"engine 已經停止：{self.error!r}")
            if self.num_unfinished() >= self.max_queued:
                raise EngineOverloaded(f"還沒結束的 request 已達上限 {self.max_queued}")
            # 長度等檢查在這裡先做，錯誤直接回給呼叫的人（不要等到 engine thread）；只讀設定，不碰 engine 狀態
            self.engine.validate(seq)
            self._pending_add.append(stream)
        self._wake.set()
        return stream

    def abort(self, stream: RequestStream) -> None:
        with self._lock:
            self._pending_abort.append(stream)
        self._wake.set()

    # ---- engine thread ----

    def _run(self) -> None:
        try:
            while not self._stop:
                self._apply_pending()
                if not self.engine.has_unfinished():
                    self._wake.wait(0.5)
                    self._wake.clear()
                    continue
                self.engine.step()
                self._record_step_outcome()
                now = monotonic()
                scheduled_at = self.engine.last_batch_scheduled_at
                if scheduled_at is not None:
                    for seq in self.engine.last_batch:
                        s = self._active.get(seq.seq_id)
                        if s is not None and s.times.first_scheduled is None:
                            s.times.first_scheduled = scheduled_at
                self._dispatch(now)
            # 停止：還沒結束的 request 都 abort，cache 全部歸還（graceful drain 在 M7）
            with self._lock:
                self._closed = True
            self._apply_pending()
            for s in list(self._active.values()):
                if not s.seq.finished:
                    self.engine.abort(s.seq)
            self._dispatch(monotonic())
        except BaseException as exc:  # engine 本身壞了：結束所有 request
            log.exception("engine thread 停止")
            with self._lock:
                self.error = exc
                self._closed = True
                pending = list(self._pending_add)
                self._pending_add.clear()
            for s in list(self._active.values()) + pending:
                self._send(
                    s,
                    StepUpdate(
                        [], True, "error", len(s.seq.prompt_ids), len(s.seq.output_ids), exc
                    ),
                )
            self._active.clear()

    def _record_step_outcome(self) -> None:
        """依剛結束的非空推理 step 更新連續失敗次數，於派送結果前呼叫。"""
        if not self.engine.last_step_ran or not self.engine.last_batch:
            return
        if all(seq.finish_reason == "error" for seq in self.engine.last_batch):
            self._consecutive_step_failures += 1
        else:
            self._consecutive_step_failures = 0

    def _apply_pending(self) -> None:
        with self._lock:
            adds = list(self._pending_add)
            aborts = list(self._pending_abort)
            self._pending_add.clear()
            self._pending_abort.clear()
            for s in adds:  # 在鎖內登記，num_unfinished() 才不會在中間少算
                self._active[s.seq.seq_id] = s
        for s in adds:
            self.engine.scheduler.add(s.seq)
        for s in aborts:
            if s.seq.seq_id in self._active and not s.seq.finished:
                self.engine.abort(s.seq)
        if aborts:
            self._dispatch(monotonic())

    def _dispatch(self, now: float) -> None:
        for seq_id, s in list(self._active.items()):
            seq = s.seq
            n = len(seq.output_ids)
            if n == s.sent and not seq.finished:
                continue
            new = seq.output_ids[s.sent : n]
            if new and s.times.first_token is None:
                s.times.first_token = now
            s.times.token_times.extend([now] * len(new))
            s.sent = n
            if seq.finished:
                s.times.finished = now
                del self._active[seq_id]
            self._send(
                s,
                StepUpdate(
                    new_token_ids=new,
                    finished=seq.finished,
                    finish_reason=seq.finish_reason,
                    num_prompt_tokens=len(seq.prompt_ids),
                    num_output_tokens=n,
                    error=seq.error,
                ),
            )

    def _send(self, s: RequestStream, update: StepUpdate) -> None:
        assert self._loop is not None
        self._loop.call_soon_threadsafe(s.queue.put_nowait, update)
