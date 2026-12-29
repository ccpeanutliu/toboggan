"""對 OpenAI-compatible server 送固定 workload，量吞吐量、TTFT、TPOT。

同一支程式可以打 vLLM 也可以打本引擎，兩邊拿到的 request 完全相同（同一個 seed）。

Request 走 /v1/completions、streaming：
- prompt 預設直接送 token id 陣列，輸入長度就是精確的 token 數，也不需要 tokenizer。
  Server 不接受 token 陣列時（暖身 request 回 4xx），自動改送文字，並用 server 回報的
  prompt_tokens 校正長度；這時輸入長度只會接近目標值，實際值記在結果裡。
- ignore_eos 是 vLLM 的擴充欄位，用來讓每個 request 都生成滿 max_tokens。
- 取樣參數用兩個模型 generation_config.json 的預設值（temperature 1.0、top_p 0.95、top_k 20），不帶 seed。

指標定義：
- ttft_s 只估計第一個 choice 抵達時間（含空文字），first_text_s 另計首段非空文字。
- TPOT 估計值取首末 choice 的時間差除以 completion_tokens − 1，無法觀測跨度時留空。
  開 MTP 時一個 chunk 可能帶多個 token，所以 token 數一律用 usage 回報的值，不數 chunk。
- 吞吐量：該並發數下所有成功 request 的 completion_tokens 總和 ÷ 整段牆鐘時間。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from itertools import chain

import httpx

from tools.bench.stream import CompletionStream
from tools.bench.timing import StreamTiming
from tools.bench.workloads import Workload

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
# 文字模式用的詞。內容不重要，只要每個 request 的組合不同。
_WORDS = (
    "amber",
    "basin",
    "cedar",
    "delta",
    "ember",
    "fjord",
    "grove",
    "harbor",
    "inlet",
    "jetty",
    "knoll",
    "lagoon",
    "meadow",
    "narrow",
    "orchard",
    "prairie",
    "quarry",
    "ridge",
    "summit",
    "tundra",
    "upland",
    "valley",
    "willow",
    "yonder",
    "zenith",
)


@dataclass(frozen=True)
class BenchOptions:
    vocab_min: int = 1000  # 隨機 token id 的範圍；避開開頭的 byte token 與尾端的特殊 token
    vocab_max: int = 200_000
    seed: int = 20261209
    warmup: int = 1
    request_timeout_s: float = 3600.0
    ignore_eos: bool = True
    prompt_mode: str = "auto"  # auto / token_ids / text

    def __post_init__(self) -> None:
        if not 0 <= self.vocab_min < self.vocab_max:
            raise ValueError(
                f"token id 範圍不合法：vocab_min={self.vocab_min}、vocab_max={self.vocab_max}"
            )
        if self.prompt_mode not in ("auto", "token_ids", "text"):
            raise ValueError(
                f"prompt_mode 只能是 auto / token_ids / text，收到 {self.prompt_mode!r}"
            )


@dataclass
class RequestResult:
    ok: bool
    status: int | None = None
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None
    e2e_s: float | None = None
    tpot_s: float | None = None
    chunks: int = 0
    empty_chunks: int = 0  # text 是空字串的 chunk 數
    first_text_s: float | None = None


def token_prompt(n: int, seed: int, opts: BenchOptions) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(opts.vocab_min, opts.vocab_max) for _ in range(n)]


def text_prompt(words: int, seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(_WORDS) for _ in range(words))


def build_body(model: str, prompt, max_tokens: int, opts: BenchOptions) -> dict:
    # 不帶 seed：vLLM 對帶 seed 的 request 要逐筆取樣，高並發時會讓 baseline 偏慢
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
    }
    if opts.ignore_eos:
        body["ignore_eos"] = True
    return body


async def _sse_lines(response: httpx.Response):
    # 只按 CR、LF、CRLF 切行。Unicode 分隔符可以合法出現在 JSON 字串中。
    pending = b""
    after_cr = False
    async for chunk in response.aiter_bytes():
        arrived = time.perf_counter()
        if not chunk:
            continue
        # CR 即可結束一行。若 LF 恰好分到下次讀取，不要多算一個空行。
        if after_cr:
            chunk = chunk.removeprefix(b"\n")
        after_cr = chunk.endswith(b"\r")
        chunk = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            yield line.decode("utf-8"), arrived
    if pending:
        raise ValueError("串流在 SSE 行中途結束")


async def one_request(client: httpx.AsyncClient, url: str, body: dict) -> RequestResult:
    stream = CompletionStream()
    timing = StreamTiming(time.perf_counter())
    status = ended = None
    try:
        async with client.stream("POST", url, json=body) as response:
            status = response.status_code
            if status != 200:
                text = (await response.aread()).decode(errors="replace")
                return RequestResult(False, status, text[:2000])
            if (
                response.headers.get("content-type", "").partition(";")[0].strip().lower()
                != "text/event-stream"
            ):
                raise ValueError("預期 text/event-stream")
            async for line, now in _sse_lines(response):
                text = stream.feed(line)
                if text is not None:
                    timing.observe(text, now)
                if stream.done and ended is None:
                    # 記下完整 DONE 的時間，仍需讀到 EOF 以檢查尾段錯誤。
                    ended = now
            prompt, completion = stream.finish()
            if completion > body["max_tokens"]:
                raise ValueError("completion_tokens 超過 max_tokens")
            if body.get("ignore_eos") and completion != body["max_tokens"]:
                raise ValueError("ignore_eos 的實際輸出長度與 max_tokens 不符")
    except Exception as exc:  # noqa: BLE001 單一 request 失敗不應中斷整組量測
        return RequestResult(
            False,
            status,
            f"{type(exc).__name__}: {exc}"[:2000],
            chunks=timing.chunks,
            empty_chunks=timing.empty_chunks,
        )
    assert ended is not None
    return RequestResult(
        True,
        status,
        prompt_tokens=prompt,
        completion_tokens=completion,
        **timing.metrics(completion, ended),
    )


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _dist(values: list[float], scale: float = 1.0) -> dict | None:
    if not values:
        return None
    scaled = [v * scale for v in values]
    return {
        "mean": sum(scaled) / len(scaled),
        "p50": percentile(scaled, 0.50),
        "p90": percentile(scaled, 0.90),
        "p99": percentile(scaled, 0.99),
    }


def summarize(results: list[RequestResult], wall_s: float) -> dict:
    ok = [r for r in results if r.ok]
    errors: list[str] = []
    for r in results:
        if not r.ok and r.error and r.error not in errors:
            errors.append(r.error)
    completion = sum(r.completion_tokens or 0 for r in ok)
    prompt = sum(r.prompt_tokens or 0 for r in ok)
    per_request_tps = [r.completion_tokens / r.e2e_s for r in ok if r.completion_tokens and r.e2e_s]
    return {
        "requests": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "errors": [e[:500] for e in errors[:3]],
        "wall_s": wall_s,
        "output_tokens_per_s": completion / wall_s if wall_s > 0 else None,
        "total_tokens_per_s": (completion + prompt) / wall_s if wall_s > 0 else None,
        "requests_per_s": len(ok) / wall_s if wall_s > 0 else None,
        "prompt_tokens_mean": prompt / len(ok) if ok else None,
        "completion_tokens_mean": completion / len(ok) if ok else None,
        "first_text_samples": sum(r.first_text_s is not None for r in ok),
        "tpot_samples": sum(r.tpot_s is not None for r in ok),
        "first_text_ms": _dist([r.first_text_s for r in ok if r.first_text_s is not None], 1000),
        "ttft_ms": _dist([r.ttft_s for r in ok if r.ttft_s is not None], 1000),
        "tpot_ms": _dist([r.tpot_s for r in ok if r.tpot_s is not None], 1000),
        "e2e_s": _dist([r.e2e_s for r in ok if r.e2e_s is not None]),
        "per_request_output_tokens_per_s": _dist(per_request_tps),
        # 開 MTP 時一個 chunk 會帶多個 token，所以 chunk 數會小於 token 數
        "chunks_mean": sum(r.chunks for r in ok) / len(ok) if ok else None,
        "empty_text_chunks": sum(r.empty_chunks for r in ok),
    }


class PromptFactory:
    """決定用 token id 還是文字，並產生每個 request 的 prompt。"""

    def __init__(self, opts: BenchOptions):
        self.opts = opts
        self.mode = opts.prompt_mode
        self.tokens_per_word: float | None = None
        self.fallback_reason: str | None = None

    async def resolve(self, client: httpx.AsyncClient, url: str, model: str) -> None:
        """auto 模式：先試 token id，被拒絕就改用文字，並量出每個詞平均幾個 token。"""
        if self.mode == "auto":
            body = build_body(model, token_prompt(16, self.opts.seed, self.opts), 2, self.opts)
            probe = await one_request(client, url, body)
            if probe.ok:
                self.mode = "token_ids"
            elif probe.status is not None and 400 <= probe.status < 500:
                self.mode = "text"
                self.fallback_reason = f"HTTP {probe.status}: {probe.error}"[:500]
            else:
                raise RuntimeError(f"探測 request 失敗：HTTP {probe.status} {probe.error}")
        if self.mode == "text":
            body = build_body(model, text_prompt(200, self.opts.seed), 2, self.opts)
            probe = await one_request(client, url, body)
            if not probe.ok or not probe.prompt_tokens:
                raise RuntimeError(
                    f"文字模式的校正 request 失敗：HTTP {probe.status} {probe.error}"
                )
            self.tokens_per_word = probe.prompt_tokens / 200

    def make(self, input_tokens: int, seed: int):
        if self.mode == "token_ids":
            return token_prompt(input_tokens, seed, self.opts)
        return text_prompt(max(1, round(input_tokens / self.tokens_per_word)), seed)


async def run_level(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    workload: Workload,
    concurrency: int,
    factory: PromptFactory,
    opts: BenchOptions,
) -> dict:
    total = workload.num_requests(concurrency)
    # seed 只由 workload 與序號決定，所以打不同 engine 時拿到的 prompt 相同
    base_seed = opts.seed + workload.input_tokens * 1_000 + concurrency * 100_000

    def body(index: int) -> dict:
        prompt = factory.make(workload.input_tokens, base_seed + index)
        return build_body(model, prompt, workload.output_tokens, opts)

    def lengths_match(result: RequestResult) -> bool:
        return (result.prompt_tokens, result.completion_tokens) == (
            workload.input_tokens,
            workload.output_tokens,
        )

    warmup_errors = []
    warmup_lengths_ok = True
    for i in range(opts.warmup):
        probe = await one_request(client, url, body(-1 - i))
        warmup_lengths_ok &= lengths_match(probe)
        if not probe.ok:
            warmup_errors.append(probe.error or f"HTTP {probe.status}")

    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)
    results: list[RequestResult] = []

    async def worker() -> None:
        while True:
            try:
                index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(await one_request(client, url, body(index)))

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - started
    # Recreate the deterministic plan outside the timer. Keep one body at a
    # time, even for the long-context workload. Arrival order is not fixed.
    digest = hashlib.sha256()
    for index in chain(range(-1, -1 - opts.warmup, -1), range(total)):
        request = body(index)
        digest.update(json.dumps(request, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return {
        "requests_sha256": digest.hexdigest(),
        "lengths_match": warmup_lengths_ok and all(map(lengths_match, results)),
        "warmup_errors": warmup_errors,
        "workload": workload.name,
        "input_tokens": workload.input_tokens,
        "output_tokens": workload.output_tokens,
        "concurrency": concurrency,
    } | summarize(results, wall)


async def run_bench_async(
    base_url: str,
    model: str,
    workloads: tuple[Workload, ...],
    opts: BenchOptions,
    meta: dict | None = None,
) -> dict:
    url = base_url.rstrip("/") + "/v1/completions"
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    timeout = httpx.Timeout(opts.request_timeout_s, connect=30.0)
    levels = []
    # trust_env=False：打的是本機，不能被環境裡的 http_proxy 帶去走 proxy。
    # Accept-Encoding identity：SSE 被壓縮的話，chunk 到達的時間會被緩衝打亂。
    async with httpx.AsyncClient(
        timeout=timeout, limits=limits, trust_env=False, headers={"Accept-Encoding": "identity"}
    ) as client:
        factory = PromptFactory(opts)
        await factory.resolve(client, url, model)
        for workload in workloads:
            for concurrency in workload.concurrency:
                level = await run_level(client, url, model, workload, concurrency, factory, opts)
                print(
                    f"[bench] {workload.name} c={concurrency}: "
                    f"{level['ok']}/{level['requests']} 成功，"
                    f"{(level['output_tokens_per_s'] or 0):.1f} tok/s",
                    flush=True,
                )
                levels.append(level)
    return {
        "schema": 2,
        "timing": {
            "ttft": "first_choice",
            "first_text": "first_nonempty_text",
            "tpot": "choice_span_per_usage_token_after_first",
            "e2e": "done",
        },
        "base_url": base_url,
        "model": model,
        "meta": meta or {},
        "options": asdict(opts),
        "prompt_mode": factory.mode,
        "prompt_mode_fallback_reason": factory.fallback_reason,
        "tokens_per_word": factory.tokens_per_word,
        "sampling": SAMPLING,
        "levels": levels,
    }


def run_bench(
    base_url: str,
    model: str,
    workloads: tuple[Workload, ...],
    opts: BenchOptions | None = None,
    meta: dict | None = None,
) -> dict:
    return asyncio.run(run_bench_async(base_url, model, workloads, opts or BenchOptions(), meta))
