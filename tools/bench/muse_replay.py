"""Deterministic Muse /v1/completions load traces with a separate warmup.

TTFT estimates time to the first SSE choice, even if empty. first_text_ms
measures the first visible fragment. Both, and end-to-end latency, start at the
planned arrival (including client queueing). TPOT estimates the span between
first and last choice divided by actual completion_tokens - 1. A single
coalesced read has no measurable TPOT. No generated text is written to disk.
"""

import asyncio
import hashlib
import json
import time

import httpx

from tools.bench.client import _sse_lines, percentile
from tools.bench.stream import CompletionStream
from tools.bench.timing import StreamTiming
from tools.common.sse import DONE, parse_data_line
from tools.golden.muse_prompts import MUSE_SHA256, _verify

OUTPUT_TOKENS = 64
_WARMUP = "raw_one_word"
_OPTIONS = {
    "temperature": 0,
    "max_tokens": OUTPUT_TOKENS,
    "ignore_eos": True,
    "add_special_tokens": False,
    "stream": True,
    "stream_options": {"include_usage": True},
}
TRACES = {
    "chatbot": (
        (0, "chat_hello"),
        (30, "chat_zh"),
        (100, "chat_system"),
        (230, "chat_multiturn"),
        (310, "chat_code"),
        (500, "chat_math_low"),
        (625, "chat_json"),
        (800, "chat_tool_result"),
    ),
    "rag": tuple((75 * i, ("chat_long_doc", "raw_long")[i % 2]) for i in range(8)),
    "batch": tuple(
        (0, name)
        for name in (
            "raw_short_en",
            "raw_code",
            "raw_zh",
            "raw_mixed",
            "raw_repeat",
            "raw_eos",
            "chat_tool_weather",
            "chat_tool_two",
        )
    ),
}


def trace_sha256(concurrency: int) -> str:
    if type(concurrency) is not int or concurrency not in (1, 2, 4, 8):
        raise ValueError("Muse concurrency must be 1, 2, 4 or 8")
    protocol = [MUSE_SHA256, _WARMUP, _OPTIONS, TRACES, concurrency]
    return hashlib.sha256(json.dumps(protocol, separators=(",", ":")).encode()).hexdigest()


def summarize(requests: list[dict], wall_s: float) -> dict:
    """Only validated completions contribute tokens. All requests contribute time."""
    good = [r for r in requests if r["ok"]]
    report = {
        "requests": requests,
        "wall_s": wall_s,
        "completed": len(good),
        "success_rate": len(good) / len(requests),
        "requests_per_s": len(good) / wall_s,
        "input_tokens_per_s": sum(r["prompt_tokens"] for r in good) / wall_s,
        "output_tokens_per_s": sum(r["completion_tokens"] for r in good) / wall_s,
    }
    for field in ("ttft_ms", "first_text_ms", "tpot_ms", "latency_ms"):
        values = [r[field] for r in good if r[field] is not None]
        report[field] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    return report


async def _request(client, url, model, ids, started):
    stream = CompletionStream()
    timing = StreamTiming(started)
    digest = hashlib.sha256()
    ended = None
    body = {**_OPTIONS, "model": model, "prompt": ids}
    try:
        async with client.stream("POST", url, json=body) as response:
            if response.status_code != 200:
                return {"ok": False, "error": f"HTTP {response.status_code}"}
            if (
                response.headers.get("content-type", "").partition(";")[0].strip().lower()
                != "text/event-stream"
            ):
                return {"ok": False, "error": "not SSE"}
            async for line, arrived in _sse_lines(response):
                text = stream.feed(line)
                data = parse_data_line(line)
                if data is not None and data != DONE:
                    event = json.loads(data)
                    if event.get("model") != model:
                        return {"ok": False, "error": "wrong model"}
                    if text is not None and event["choices"][0].get("finish_reason") not in (
                        None,
                        "length",
                    ):
                        return {"ok": False, "error": "unexpected stop"}
                if text is not None:
                    digest.update(text.encode())
                    timing.observe(text, arrived)
                if stream.done and ended is None:
                    ended = arrived
            prompt, output = stream.finish()
    except (httpx.HTTPError, ValueError, RecursionError) as exc:
        # Stream parser errors may include generated text or endpoint details.
        return {"ok": False, "error": type(exc).__name__}
    if (prompt, output) != (len(ids), OUTPUT_TOKENS):
        return {
            "ok": False,
            "error": "usage mismatch",
            "prompt_tokens": prompt,
            "completion_tokens": output,
        }
    if ended is None or timing.first_text is None:
        return {"ok": False, "error": "no visible output"}
    metrics = timing.metrics(output, ended)
    return {
        "ok": True,
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "output_sha256": digest.hexdigest(),
        "ttft_ms": metrics["ttft_s"] * 1000,
        "first_text_ms": metrics["first_text_s"] * 1000,
        "latency_ms": metrics["e2e_s"] * 1000,
        "tpot_ms": None if metrics["tpot_s"] is None else metrics["tpot_s"] * 1000,
        "chunks": timing.chunks,
    }


async def _run(client, url, model, prompts, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def issue(key, origin, delay, case):
        target = origin + delay / 1000
        while (remaining := target - time.perf_counter()) > 0:
            await asyncio.sleep(remaining)
        async with slots:
            dispatch = time.perf_counter()
            row = await _request(client, url, model, prompts[case], target)
            return {
                "id": key,
                "case_id": case,
                "arrival_ms": delay,
                "dispatch_ms": (dispatch - origin) * 1000,
                **row,
            }

    warmup = await issue("warmup", time.perf_counter(), 0, _WARMUP)
    workloads = {}
    for name, schedule in TRACES.items():
        origin = time.perf_counter()
        requests = await asyncio.gather(
            *(issue(f"{name}-{i}", origin, delay, case) for i, (delay, case) in enumerate(schedule))
        )
        workloads[name] = summarize(requests, time.perf_counter() - origin)
    return {
        "concurrency": concurrency,
        "trace_sha256": trace_sha256(concurrency),
        "warmup": warmup,
        "workloads": workloads,
    }


def replay(
    base_url: str, model: str, prompts: dict[str, list[int]], *, concurrency: int = 8
) -> dict:
    """Replay the exact frozen Muse inputs, never substitute text or synthetic tokens."""
    trace_sha256(concurrency)
    _verify(prompts, MUSE_SHA256)
    base = base_url.rstrip("/")
    url = base + ("/completions" if base.endswith("/v1") else "/v1/completions")

    async def run():
        async with httpx.AsyncClient(timeout=3600.0, trust_env=False) as client:
            return await _run(client, url, model, prompts, concurrency)

    return asyncio.run(run())
