import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from tools.bench import client
from tools.bench import muse_replay as replay
from tools.golden.muse_prompts import TOKEN_COUNTS


class Fragments(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts = parts

    async def __aiter__(self):
        for part in self.parts:
            yield part


def events(prompt=2, completion=64, model="muse", reason="length", text="漢🚀"):
    def event(choices, **other):
        obj = {"model": model, "choices": choices, **other}
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    return [
        event([{"text": "", "finish_reason": None}]),
        event([{"text": text, "finish_reason": reason}]),
        event([], usage=usage),
        b"data: [DONE]\n\n",
    ]


def response(parts):
    return httpx.Response(
        200, stream=Fragments(parts), headers={"Content-Type": "text/event-stream"}
    )


def call(parts):
    async def run():
        transport = httpx.MockTransport(lambda request: response(parts))
        async with httpx.AsyncClient(transport=transport) as http:
            return await replay._request(http, "http://local/v1/completions", "muse", [2, 5], 0)

    return asyncio.run(run())


def test_client_times_choices_and_done_not_reads(monkeypatch):
    a, b, usage, done = events()
    cut = b.index("漢".encode()) + 1
    ticks = iter([0.01, 0.02, 0.073, 0.08, 0.11])
    monkeypatch.setattr(client, "time", SimpleNamespace(perf_counter=ticks.__next__))
    row = call([a, b[:cut], b[cut:], usage, done])
    assert row["ok"] and row["chunks"] == 2
    assert row["ttft_ms"] == 10 and row["first_text_ms"] == 73
    assert row["latency_ms"] == 110 and row["tpot_ms"] == pytest.approx(1)
    assert row["output_sha256"] == hashlib.sha256("漢🚀".encode()).hexdigest()
    assert "漢" not in str(row)


@pytest.mark.parametrize(
    "parts",
    [
        events(prompt=3),
        events(completion=63),
        events(model="other"),
        events(reason="stop"),
        events(text=""),
        events()[:-1],
        events() + [b"data: private-error\n\n"],
        [b"data: private-error\n\n"],
    ],
)
def test_reject_bad_stream_without_disclosing_payload(parts):
    row = call(parts)
    assert not row["ok"] and "error" in row
    assert "漢" not in str(row) and "private" not in str(row)


def test_real_schedule_offline(monkeypatch):
    prompts = {key: [i + 5] * n for i, (key, n) in enumerate(TOKEN_COUNTS.items())}
    digest = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(replay, "MUSE_SHA256", digest)
    active = peak = 0
    bodies = []

    async def handle(request):
        nonlocal active, peak
        assert request.method == "POST" and str(request.url) == "http://local/v1/completions"
        body = json.loads(request.content)
        bodies.append(body)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return response([b"".join(events(prompt=len(body["prompt"])))])

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handle), **kw)
    )
    result = replay.replay("http://local/v1/", "muse", prompts, concurrency=2)
    assert peak == 2 and len(bodies) == 25
    assert result["trace_sha256"] == replay.trace_sha256(2) != replay.trace_sha256(8)
    assert result["warmup"]["case_id"] == "raw_one_word" and result["warmup"]["ok"]
    cases = ["raw_one_word"]
    assert tuple(result["workloads"]) == ("chatbot", "rag", "batch")
    for name, data in result["workloads"].items():
        assert data["completed"] == 8 and data["success_rate"] == 1
        assert data["output_tokens_per_s"] == 512 / data["wall_s"]
        assert data["tpot_ms"] == {"p50": None, "p95": None}
        for i, (row, (delay, key)) in enumerate(
            zip(data["requests"], replay.TRACES[name], strict=True)
        ):
            cases.append(key)
            assert row["id"] == f"{name}-{i}" and row["case_id"] == key
            assert row["arrival_ms"] == delay and row["dispatch_ms"] >= delay - 1e-5
            assert row["dispatch_ms"] <= delay + row["ttft_ms"] + 1e-5
    for body, key in zip(bodies, cases, strict=True):
        assert body == {
            "prompt": prompts[key],
            "model": "muse",
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
            "add_special_tokens": False,
        }
    prompts["raw_long"][0] += 1
    with pytest.raises(ValueError):
        replay.replay("http://local", "muse", prompts)
    assert len(bodies) == 25


@pytest.mark.parametrize("value", [True, 1.0, 0, 3, 16])
def test_invalid_concurrency(value):
    with pytest.raises(ValueError):
        replay.trace_sha256(value)


def test_partial_failure_counts_no_tokens():
    def success(ms):
        return dict(
            ok=True,
            prompt_tokens=5,
            completion_tokens=64,
            ttft_ms=ms,
            first_text_ms=ms,
            tpot_ms=None,
            latency_ms=ms,
        )

    data = replay.summarize([success(10), success(30), {"ok": False, "prompt_tokens": 55}], 2)
    assert data["success_rate"] == 2 / 3
    assert data["requests_per_s"] == 1
    assert data["input_tokens_per_s"] == 5 and data["output_tokens_per_s"] == 64
    assert data["latency_ms"] == {"p50": 20, "p95": 29}


def test_real_muse_server_sse_roundtrip(tiny_qwen3_8, tmp_path):
    from engine.frontend.tokenizer import Tokenizer
    from engine.loader.muse import load_muse
    from engine.models.muse import MuseForCausalLM
    from engine.server.app import build_app
    from tests.server.conftest import make_server
    from tests.support.tiny import build_tiny_muse

    build_tiny_muse().save_pretrained(tmp_path)
    model = MuseForCausalLM(load_muse(tmp_path))
    server = make_server(model, Tokenizer(tiny_qwen3_8), tmp_path, served_names=["muse"], muse=True)
    app = build_app(server)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http,
        ):
            return await replay._request(
                http, "http://local/v1/completions", "muse", [1, 27], replay.time.perf_counter()
            )

    row = asyncio.run(asyncio.wait_for(run(), timeout=10))
    assert row["ok"], row
    assert row["prompt_tokens"] == 2 and row["completion_tokens"] == 64
    # ASGITransport buffers until the whole response is available.
    assert 0 < row["ttft_ms"] <= row["first_text_ms"] <= row["latency_ms"]
    assert row["tpot_ms"] is None
    server.engine.engine.cache.check_idle()
