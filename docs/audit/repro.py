"""Run with Python 3.12 from the root of Toboggan at 648ee55. CPU only, no weights."""

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import torch

sys.path.insert(0, str(Path.cwd()))
from engine.cache.spec import CacheSpec  # noqa: E402
from engine.core.engine import EngineConfig, LLMEngine  # noqa: E402
from engine.core.scheduler import SchedulerConfig  # noqa: E402
from engine.core.sequence import SamplingParams  # noqa: E402
from engine.server.async_engine import AsyncEngine  # noqa: E402
from tools.accept.preflight import check_gpu  # noqa: E402
from tools.bench.client import one_request  # noqa: E402


class Tiny:
    device = "cpu"
    cfg = SimpleNamespace(vocab_size=4, eos_token_ids=())
    cache_spec = CacheSpec([0], 1, 2, torch.float32, [])
    delay = 0

    def forward(self, batch, view):
        if self.delay:
            time.sleep(self.delay)
        return torch.tensor([[0.0, 1.0, 0.0, 0.0]]).repeat(batch.num_seqs, 1)

    def logits(self, hidden):
        return hidden


def engine():
    sched = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=4, max_model_len=32)
    return LLMEngine(Tiny(), EngineConfig(16, block_size=4, scheduler=sched))


def params(n=1):
    return SamplingParams(max_tokens=n, temperature=0)


def scheduling():
    e = engine()
    chat = e.add_request([1], params(8))
    e.step()
    before = len(chat.output_ids)
    for _ in range(64):
        short = e.add_request([2], params())
        e.step()
        assert short.finished
    after = len(chat.output_ids)
    e.step()
    resumed = len(chat.output_ids)
    e.abort(chat)
    e.cache.check_idle()
    print(f"chat tokens before={before} after_64_short={after} after_next_step={resumed}")
    assert (before, after, resumed) == (1, 1, 2)
    rag = e.add_request([1] * 17, params())
    e.step()
    print(f"prefill budget=4 computed={rag.num_computed}")
    assert rag.num_computed == 17
    e.cache.check_idle()


def admission():
    for prompts, ps in [([[1], [4]], params()), ([[1], [2]], [params()])]:
        e = engine()
        try:
            e.generate(prompts, ps)
        except ValueError as exc:
            print(f"batch error={type(exc).__name__} waiting={len(e.scheduler.waiting)}")
        else:
            raise AssertionError("expected invalid input")
        assert len(e.scheduler.waiting) == 1
        orphan = e.scheduler.waiting[0]
        e.generate([[3]], params())
        assert orphan.finished
        print("orphan executed during next generate:", orphan.finished)
        e.cache.check_idle()


async def metrics():
    e = engine()
    e.model.delay = 0.05
    server = AsyncEngine(e)
    server.start()
    try:
        stream = server.submit([1], params())
        update = await asyncio.wait_for(anext(stream), 5)
        assert update.finished and not update.error
        t = stream.times
        print(
            f"50ms fake forward: queue_ms={(t.first_scheduled - t.arrival) * 1000:.2f} "
            f"inference_ms={(t.finished - t.first_scheduled) * 1000:.2f} "
            f"queue_equals_ttft={t.first_scheduled == t.first_token}"
        )
        assert t.first_scheduled == t.first_token == t.finished
    finally:
        server.stop()
    e.cache.check_idle()


async def stream_check():
    for text, done in [("x", True), ("x", False), ("", False)]:
        events = [
            {"choices": [{"text": text, "finish_reason": "length"}]},
            {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ]
        body = "".join("data: " + json.dumps(x) + "\n\n" for x in events)
        if done:
            body += "data: [DONE]\n\n"

        def reply(request, data=body):
            return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            r = await one_request(client, "https://audit.invalid/v1/completions", {"max_tokens": 1})
        print(f"text={text!r} DONE={done} bench_ok={r.ok} ttft_observed={r.ttft_s is not None}")
        assert r.ok and r.ttft_s is not None


def preflight():
    with patch("tools.accept.preflight.shutil.which", return_value=None):
        missing = check_gpu(False)[0]
    result = SimpleNamespace(returncode=0, stdout="0, Mock, 1234, 1.0", stderr="")
    with (
        patch("tools.accept.preflight.shutil.which", return_value="mock"),
        patch("tools.accept.preflight.subprocess.run", return_value=result),
        patch("torch.cuda.is_available", return_value=False),
    ):
        optional = check_gpu(False)[0]
        required = check_gpu(True)[0]
    print(
        f"mock nvidia-smi absent={missing} present_without_cuda={optional} required_without_cuda={required}"
    )
    assert (missing, optional, required) == ("skip", "pass", "fail")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    print("torch", torch.__version__, "httpx", httpx.__version__)
    scheduling()
    admission()
    asyncio.run(metrics())
    asyncio.run(stream_check())
    preflight()
    print("Reproduced baseline behaviors. No GPU or model inference benchmark.")
