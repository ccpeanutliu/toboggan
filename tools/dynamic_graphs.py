"""M4-E: timed synthetic arrivals through the real AsyncEngine or HTTP/SSE (pre-tokenized)."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from math import ceil
from statistics import median
from time import monotonic
from unittest.mock import patch

import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.frontend.tokenizer import Tokenizer
from engine.loader.safetensors import load_qwen3_8
from engine.server.app import Server, ServerConfig
from engine.server.async_engine import AsyncEngine
from tools.bench.client import one_request
from tools.common.config import load_config, model_config
from tools.golden.prompts import PROMPTS
from tools.http_profile import _client
from tools.layerdiff.diff import encode_prompt


@dataclass(frozen=True)
class Arrival:
    name: str
    ms: int
    length: int
    cancel_at: int | None = None


def traffic(names, profile, full=False):
    if len(names) != 18:
        raise ValueError("expected the 18 M2 prompts")
    if profile == "burst":
        offsets = [0] * 7 + [150] * 4 + [750] * 3 + [1600] * 4
    elif profile == "paced":
        offsets = [i * 450 + (0, 70, -80)[i % 3] for i in range(18)]
    else:
        raise ValueError(profile)
    jobs = [
        Arrival(name, offsets[i], 64 if full else (8, 12, 16, 10)[i % 4])
        for i, name in enumerate(names)
    ]
    # Two additional clients leave mid-stream. All 18 primary requests must finish.
    jobs.extend([Arrival(names[2], 100, 16, 2), Arrival(names[4], 1320, 16, 3)])
    return sorted(jobs, key=lambda x: x.ms)


def verify(job, ids, reason, reference):
    n = len(ids)
    if job.cancel_at is None:
        ok = reason == "length" and n == job.length
    else:
        # An already running step may still dispatch tokens after abort().
        ok = reason == "abort" and job.cancel_at <= n < job.length
    if not ok or ids != reference[:n]:
        raise RuntimeError(f"{job.name}: unexpected {reason}, length or token mismatch at {n=}")


async def consume(stream, job, reference, start):
    ids = []
    async for update in stream:
        if update.error is not None:
            raise RuntimeError(job.name) from update.error
        ids.extend(update.new_token_ids)
        if len(ids) == job.cancel_at:
            stream.abort()
    verify(job, ids, update.finish_reason, reference)
    t = stream.times
    return dict(
        name=job.name,
        reason=update.finish_reason,
        tokens=len(ids),
        submit_lag_ms=(t.arrival - start) * 1000 - job.ms,
        ttft_ms=(t.first_token - t.arrival) * 1000,
        latency_ms=(t.finished - t.arrival) * 1000,
    )


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


async def run_streams(server, jobs, prompts, truth):
    start = monotonic()
    try:
        async with asyncio.TaskGroup() as group:
            tasks = []
            for index, job in enumerate(jobs):
                delay = start + job.ms / 1000 - monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                # Queue the entire initial burst before the worker starts.
                if job.ms and not server.healthy:
                    raise RuntimeError("engine stopped")
                stream = server.submit(
                    prompts[job.name],
                    SamplingParams(temperature=0, max_tokens=job.length, ignore_eos=True),
                )
                tasks.append(group.create_task(consume(stream, job, truth[job.name], start)))
                if job.ms == 0 and (index + 1 == len(jobs) or jobs[index + 1].ms > 0):
                    server.start()
    finally:
        server.stop()
    if server.engine.model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = monotonic() - start
    return [task.result() for task in tasks], elapsed


class RecordingServer(Server):
    """Two M2 prompts encode identically. Keep one stream per occurrence."""

    def submit(self, prompt_ids, params):
        key = (tuple(prompt_ids), params.max_tokens)
        stream = super().submit(prompt_ids, params)
        self.streams.setdefault(key, []).append(stream)
        return stream


async def run_http(server, jobs, prompts, truth, tok, origin=None):
    config = ServerConfig(["dynamic"], str(tok.path), server.engine.config.scheduler.max_model_len)
    api = RecordingServer(config, server, tok)
    api.streams = {}

    async def request(client, job, start):
        await asyncio.sleep(max(0, start + job.ms / 1000 - monotonic()))
        ids = prompts[job.name]
        body = dict(
            model=api.model_name,
            prompt=ids,
            add_special_tokens=False,
            max_tokens=job.length,
            temperature=0,
            ignore_eos=True,
            stream=True,
            stream_options={"include_usage": True},
        )
        lag = (monotonic() - start) * 1000 - job.ms
        result = await one_request(client, "http://localhost/v1/completions", body)
        if not result.ok or (result.prompt_tokens, result.completion_tokens) != (
            len(ids),
            job.length,
        ):
            raise RuntimeError(f"{job.name}: HTTP or usage mismatch: {result.error}")
        return dict(
            name=job.name,
            reason="length",
            tokens=result.completion_tokens,
            submit_lag_ms=lag,
            first_text_ms=None if result.first_text_s is None else result.first_text_s * 1000,
            ttft_ms=result.ttft_s * 1000,
            **({} if origin is None else {"start_offset_s": start - origin}),
            latency_ms=result.e2e_s * 1000,
        )

    async with _client(api) as client:
        start = monotonic()
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(request(client, job, start)) for job in jobs]
        if server.engine.model.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = monotonic() - start
        if server.num_unfinished():
            raise RuntimeError("pending HTTP requests")
        # Identical greedy inputs and lengths have the same reference in either order.
        for job in jobs:
            key = (tuple(prompts[job.name]), job.length)
            seq = api.streams[key].pop().seq
            verify(job, seq.output_ids, seq.finish_reason, truth[job.name])
        if any(api.streams.values()):
            raise RuntimeError("extra HTTP submissions")
    return [task.result() for task in tasks], elapsed


async def trial(engine, jobs, prompts, truth, http_tokenizer=None, *, origin=None):
    if not jobs or jobs[0].ms != 0:
        raise ValueError("first arrival must be at zero")
    server = AsyncEngine(engine)
    graphs = engine.model.decode_graphs
    before = graphs.replays if graphs else 0
    old_plans = set(graphs.plans) if graphs else set()
    preemptions = engine.scheduler.num_preemptions
    prefill, decode = Counter(), Counter()
    schedule = engine.scheduler.schedule

    def observe():
        batch = schedule()
        if batch is not None:
            (prefill if batch.is_prefill else decode)[len(batch.seqs)] += 1
        return batch

    cuda = engine.model.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
    with patch.object(engine.scheduler, "schedule", observe):
        if http_tokenizer is None:
            rows, elapsed = await run_streams(server, jobs, prompts, truth)
        else:
            rows, elapsed = await run_http(server, jobs, prompts, truth, http_tokenizer, origin)
    if server.error or server.num_unfinished() or engine.has_unfinished():
        raise RuntimeError("failed to drain") from server.error
    engine.cache.check_idle()
    completed = [row for row in rows if row["reason"] == "length"]
    hits = graphs.replays - before if graphs else 0
    if graphs and hits != sum(decode[n] for n in graphs.sizes):
        raise RuntimeError("unexpected graph coverage")
    result = dict(
        seconds=elapsed,
        useful_tps=sum(r["tokens"] for r in completed) / elapsed,
        ttft_p95_ms=p95([r["ttft_ms"] for r in completed]),
        latency_p95_ms=p95([r["latency_ms"] for r in completed]),
        max_lag_ms=max(r["submit_lag_ms"] for r in rows),
        prefill=dict(prefill),
        decode=dict(decode),
        replays=hits,
        captures=sorted(set(graphs.plans) - old_plans) if graphs else [],
        preemptions=engine.scheduler.num_preemptions - preemptions,
        requests=rows,
    )
    if cuda:
        result.update(
            net_bytes=torch.cuda.memory_allocated() - allocated,
            peak_extra_bytes=torch.cuda.max_memory_allocated() - allocated,
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proxy.qwen3_5_0_8b.toml")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--profile", choices=["burst", "paced"], default="burst")
    parser.add_argument("--full", action="store_true", help="64-token graph correctness run only")
    parser.add_argument(
        "--http",
        action="store_true",
        help="18 HTTP/SSE clients over a private Unix socket, no cancellations",
    )
    args = parser.parse_args()
    cfg = model_config(load_config(args.config), "qwen3_5_0_8b")
    tok = Tokenizer(cfg["path"])
    prompts = {
        p.id: ids
        for p in PROMPTS
        if len(ids := encode_prompt(tok, p, cfg["golden"]["thinking"])) <= 1024
    }
    jobs = traffic(list(prompts), args.profile, args.full)
    if args.http:
        jobs = [j for j in jobs if j.cancel_at is None]
    model, _ = load_qwen3_8(
        cfg["path"],
        torch.bfloat16,
        "cuda",
        request_local=True,
        hf_conv=True,
        decode_graphs=tuple(args.sizes),
    )
    graphs = model.decode_graphs
    model.decode_graphs = None
    truth = {
        name: greedy(model, p, max(j.length for j in jobs if j.name == name), stop_at_eos=False)
        for name, p in prompts.items()
    }
    limit = max(1024, 1 + max(len(prompts[j.name]) + j.length for j in jobs))
    config = EngineConfig(
        num_kv_blocks=8 * ceil(limit / 16),
        scheduler=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=limit),
    )
    engine = LLMEngine(model, config)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        profile=args.profile,
        http=args.http,
        sizes=args.sizes,
        arrivals=[asdict(j) for j in jobs],
        prompt_lengths={k: len(v) for k, v in prompts.items()},
        runs=[],
    )
    # First A/G are cold observations. Then use both directions equally.
    for mode in "G" if args.full else "AGAGGAGAAG":
        model.decode_graphs = graphs if mode == "G" else None
        row = asyncio.run(
            asyncio.wait_for(
                trial(engine, jobs, prompts, truth, tok if args.http else None), timeout=300
            )
        )
        row["mode"] = mode
        report["runs"].append(row)
        print(
            mode,
            round(row["seconds"], 3),
            row["decode"],
            row["replays"],
            row["captures"],
            file=sys.stderr,
            flush=True,
        )
    if not args.full:
        report["median"] = {
            mode: {
                key: median(r[key] for r in report["runs"][2:] if r["mode"] == mode)
                for key in ("seconds", "useful_tps", "ttft_p95_ms", "latency_p95_ms")
            }
            for mode in "AG"
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
