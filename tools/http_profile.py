"""以相同 token 比較 generate 與本機 HTTP 串流。單請求診斷，不含網路或模型載入。

python -m tools.http_profile --model-dir PATH [--device cpu|cuda] [--dtype fp32|bf16]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from contextlib import asynccontextmanager

import httpx
import torch
import uvicorn

from engine.core.sequence import SamplingParams
from engine.frontend.tokenizer import Tokenizer
from engine.server.app import Server, ServerConfig, build_app
from engine.server.async_engine import AsyncEngine, RequestStream, RequestTimes
from tools.bench.client import RequestResult, one_request
from tools.common.single_request import (
    build_engine,
    fixed_prompt,
    measure_direct,
    parse_args,
    sampling_modes,
    validate_run,
)


class _TimedTokenizer(Tokenizer):
    # 只計背景執行緒內的 encode，不含等待鎖與 executor 的時間。
    encode_s: float | None = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        start = time.perf_counter()
        ids = super().encode(text, add_special_tokens)
        self.encode_s = time.perf_counter() - start
        return ids


class _ProfileServer(Server):
    # 工具一次只送一筆請求。直接讀取該筆的時間與 token，避免從 histogram 反推。
    stream: RequestStream | None = None

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> RequestStream:
        self.stream = super().submit(prompt_ids, params)
        return self.stream


@asynccontextmanager
async def _client(server: Server):
    """透過私有目錄內的 Unix socket 保留 HTTP 分塊與 SSE 抵達時間。"""
    with tempfile.TemporaryDirectory() as root:
        path = f"{root}/api.sock"
        config = uvicorn.Config(
            build_app(server), uds=path, ws="none", log_config=None, access_log=False, lifespan="on"
        )
        runner = uvicorn.Server(config)
        task = asyncio.create_task(runner.serve())
        try:
            async with asyncio.timeout(30):
                while not runner.started:
                    if task.done():
                        await task
                        raise RuntimeError("HTTP server 啟動失敗")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=path), trust_env=False, timeout=300
            ) as client:
                yield client
        finally:
            runner.should_exit = True
            if not runner.started and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            else:
                await task


def _timings(t: RequestTimes, result: RequestResult, encode_s: float | None) -> dict:
    scheduled, first, end = t.first_scheduled, t.first_token, t.finished
    if (
        scheduled is None
        or first is None
        or end is None
        or not t.arrival <= scheduled <= first <= end
    ):
        raise RuntimeError("引擎時間戳缺漏或順序不正確")
    if (
        result.ttft_s is None
        or result.e2e_s is None
        or not 0 <= result.ttft_s <= result.e2e_s
        or (
            result.first_text_s is not None
            and not result.ttft_s <= result.first_text_s <= result.e2e_s
        )
    ):
        raise RuntimeError("HTTP 時間戳缺漏或順序不正確")
    return {
        "encode_ms": None if encode_s is None else encode_s * 1000,
        "queue_ms": (scheduled - t.arrival) * 1000,
        "engine_ttft_ms": (first - t.arrival) * 1000,
        "inference_ms": (end - scheduled) * 1000,
        "engine_e2e_ms": (end - t.arrival) * 1000,
        "http_first_choice_ms": result.ttft_s * 1000,
        "http_first_text_ms": None if result.first_text_s is None else result.first_text_s * 1000,
        "http_done_ms": result.e2e_s * 1000,
    }


async def _request(
    client: httpx.AsyncClient,
    server: _ProfileServer,
    prompt: str | list[int],
    prompt_ids: list[int],
    params: SamplingParams,
    expected: list[int],
) -> dict:
    server.tok.encode_s = None
    server.stream = None
    body = {
        "model": server.model_name,
        "prompt": prompt,
        "add_special_tokens": False,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "seed": params.seed,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    result = await one_request(client, "http://localhost/v1/completions", body)
    if not result.ok:
        raise RuntimeError(f"HTTP 串流失敗 ({result.status}): {result.error}")
    stream = server.stream
    if stream is None or stream.seq.prompt_ids != prompt_ids or stream.seq.sampling != params:
        raise RuntimeError("HTTP 與直接生成的輸入 token 或取樣參數不一致")
    if (result.prompt_tokens, result.completion_tokens) != (len(prompt_ids), len(expected)):
        raise RuntimeError("HTTP usage 與引擎 token 數不一致")
    if isinstance(prompt, str) != (server.tok.encode_s is not None):
        raise RuntimeError("分詞計時與輸入類型不符")
    validate_run(server.engine.engine, [stream.seq], "HTTP", params.max_tokens, expected)
    return _timings(stream.times, result, server.tok.encode_s)


async def _run(args: argparse.Namespace) -> list[dict]:
    tok = _TimedTokenizer(args.model_dir)
    text, ids = fixed_prompt(tok, args.prompt_tokens)
    engine = build_engine(args)
    rows = []
    modes = sampling_modes(args)
    # 啟動 AsyncEngine 前完成直接生成，避免兩個執行緒同時操作引擎。
    outputs = {}
    for mode, params in modes:
        durations, outputs[mode] = measure_direct(
            engine,
            ids,
            mode,
            params,
            warmup=args.warmup,
            repeats=args.repeats,
            is_cuda=args.device == "cuda",
        )
        rows.append({"mode": mode, "direct_generate_ms": [ns / 1e6 for ns in durations]})

    cfg = ServerConfig(["profile"], args.model_dir, engine.config.scheduler.max_model_len)
    server = _ProfileServer(cfg, AsyncEngine(engine), tok)
    async with _client(server) as client:
        for row, (mode, params) in zip(rows, modes, strict=True):
            for key, prompt in (("http_ids", ids), ("http_text", text)):
                samples = []
                for i in range(args.warmup + args.repeats):
                    sample = await _request(client, server, prompt, ids, params, outputs[mode])
                    if i >= args.warmup:
                        samples.append(sample)
                row[key] = samples
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, "python -m tools.http_profile")
    rows = asyncio.run(_run(args))
    print(
        json.dumps(
            {
                "device": args.device,
                "dtype": args.dtype,
                "torch_version": torch.__version__,
                "torch_num_threads": torch.get_num_threads(),
                "transport": "http_unix_socket",
                "prompt_tokens": args.prompt_tokens,
                "max_tokens": args.max_tokens,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "seed": args.seed,
                "rows": rows,
            },
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
