from __future__ import annotations

import pytest

from tools.bench.client import (
    BenchOptions,
    RequestResult,
    build_body,
    percentile,
    run_bench,
    summarize,
    token_prompt,
)
from tools.bench.workloads import PLAN_WORKLOADS, Workload, from_config, select

SMALL = (Workload("small", input_tokens=40, output_tokens=12, concurrency=(1, 3), requests=6),)
OPTS = BenchOptions(vocab_min=1, vocab_max=400, warmup=1)


def test_plan_workloads_match_the_plan():
    by_name = {w.name: w for w in PLAN_WORKLOADS}
    assert (
        by_name["rollout_512_2048"].input_tokens,
        by_name["rollout_512_2048"].output_tokens,
    ) == (512, 2048)
    assert by_name["rollout_512_2048"].concurrency == (1, 32, 64)
    assert by_name["uncached_8k_1k"].concurrency == (1, 32)
    assert by_name["long_100k_1k"].concurrency == (1,)
    assert by_name["rollout_512_2048"].num_requests(64) == 256
    assert by_name["rollout_512_2048"].num_requests(1) == 8


def test_workload_selection():
    assert [w.name for w in select(PLAN_WORKLOADS, ["long_100k_1k"])] == ["long_100k_1k"]
    with pytest.raises(ValueError):
        select(PLAN_WORKLOADS, ["nope"])
    custom = from_config([{"name": "x", "input_tokens": 1, "output_tokens": 2, "concurrency": [1]}])
    assert custom[0].requests is None and from_config(None) is PLAN_WORKLOADS


def test_percentile_interpolates():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([5.0], 0.99) == 5.0
    assert percentile([], 0.5) is None


def test_token_prompt_is_deterministic_and_in_range():
    a = token_prompt(100, seed=7, opts=OPTS)
    assert a == token_prompt(100, seed=7, opts=OPTS) != token_prompt(100, seed=8, opts=OPTS)
    assert all(1 <= t < 400 for t in a)
    assert all(1000 <= t < 200_000 for t in token_prompt(100, seed=7, opts=BenchOptions()))
    with pytest.raises(ValueError, match="token id 範圍"):
        BenchOptions(vocab_min=1000, vocab_max=400)


def test_summarize_aggregates_requests():
    results = [
        RequestResult(
            True,
            200,
            None,
            prompt_tokens=10,
            completion_tokens=21,
            ttft_s=0.5,
            e2e_s=2.5,
            tpot_s=0.1,
        ),
        RequestResult(
            True,
            200,
            None,
            prompt_tokens=10,
            completion_tokens=11,
            ttft_s=1.5,
            e2e_s=2.0,
            tpot_s=0.05,
        ),
        RequestResult(False, 500, "boom"),
    ]
    s = summarize(results, wall_s=4.0)
    assert (s["ok"], s["failed"], s["errors"]) == (2, 1, ["boom"])
    assert s["output_tokens_per_s"] == 8.0
    assert s["total_tokens_per_s"] == 13.0
    assert s["ttft_ms"]["p50"] == 1000.0
    assert s["tpot_ms"]["mean"] == pytest.approx(75.0)


def test_bench_against_fake_server(fake_server):
    url = fake_server("--token-delay", "0.002")
    result = run_bench(url, "fake-model", SMALL, BenchOptions(vocab_min=1, vocab_max=400))
    assert result["prompt_mode"] == "token_ids"
    assert [level["concurrency"] for level in result["levels"]] == [1, 3]
    for level in result["levels"]:
        assert (level["ok"], level["failed"]) == (6, 0)
        assert level["prompt_tokens_mean"] == 40  # token id 模式的輸入長度是精確的
        assert level["completion_tokens_mean"] == 12
        # 每個 token 延遲 2 ms，TPOT 應該落在這附近
        assert 1.5 < level["tpot_ms"]["p50"] < 20
        assert level["ttft_ms"]["p50"] > 1.5
    # 並發 3 的吞吐量要明顯高於並發 1
    assert (
        result["levels"][1]["output_tokens_per_s"]
        > 1.5 * result["levels"][0]["output_tokens_per_s"]
    )


def test_bench_falls_back_to_text_prompts(fake_server):
    url = fake_server("--reject-token-prompts")
    result = run_bench(url, "fake-model", SMALL, OPTS)
    assert result["prompt_mode"] == "text"
    assert "token id prompts are not supported" in result["prompt_mode_fallback_reason"]
    assert result["tokens_per_word"] == 3  # 假 server 每個詞算 3 個 token
    level = result["levels"][0]
    assert level["failed"] == 0
    assert abs(level["prompt_tokens_mean"] - 40) <= 3  # 文字模式只能接近目標長度


def test_bench_records_failures(fake_server):
    url = fake_server()
    result = run_bench(
        url, "fake-model", SMALL, BenchOptions(vocab_min=1, vocab_max=400, prompt_mode="token_ids")
    )
    assert result["levels"][0]["failed"] == 0
    bad = run_bench(
        url, "wrong-model", SMALL, BenchOptions(vocab_min=1, vocab_max=400, prompt_mode="token_ids")
    )
    level = bad["levels"][0]
    assert (level["ok"], level["failed"]) == (0, 6)
    assert "does not exist" in level["errors"][0]
    assert level["output_tokens_per_s"] == 0


def test_body_has_no_seed():
    """帶 seed 的 request 會讓 vLLM 逐筆取樣，baseline 會偏慢。"""
    body = build_body("m", [1, 2, 3], 8, BenchOptions())
    assert "seed" not in body and body["ignore_eos"] is True and body["prompt"] == [1, 2, 3]
    assert body["stream_options"] == {"include_usage": True}


def test_tpot_uses_usage_tokens_when_a_chunk_carries_several(fake_server):
    """開 MTP 時一個 chunk 帶多個 token：TPOT 要用 usage 的 token 數算，不能數 chunk。"""
    url = fake_server("--tokens-per-chunk", "4", "--token-delay", "0.02")
    level = run_bench(url, "fake-model", SMALL, OPTS)["levels"][0]
    assert level["failed"] == 0 and level["completion_tokens_mean"] == 12
    assert level["chunks_mean"] == 3  # 12 個 token 分成 3 個 chunk
    # 3 個 chunk 之間有 2 段各 20 ms 的間隔，除以 (12 - 1) 個 token，約 3.6 ms。
    # 如果錯用 chunk 數去除，會得到約 20 ms。
    assert 2.5 < level["tpot_ms"]["p50"] < 8


def test_empty_text_chunks_still_count(fake_server):
    """隨機輸入加 ignore_eos 時模型常吐特殊 token，chunk 的文字是空的，但 token 確實生成了。"""
    url = fake_server("--empty-text", "--token-delay", "0.002")
    result = run_bench(url, "fake-model", SMALL, OPTS)
    assert result["prompt_mode"] == "token_ids"  # 探測 request 不能因為文字是空的就失敗
    level = result["levels"][0]
    assert (level["ok"], level["failed"]) == (6, 0)
    assert level["empty_text_chunks"] == 6 * 12
    assert level["tpot_ms"]["p50"] > 1.5 and level["ttft_ms"]["p50"] > 1.5


def _request(monkeypatch, frames, *, content_type="text/event-stream"):
    import asyncio
    from types import SimpleNamespace

    import httpx

    from tools.bench import client as bench

    now = 0.0
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: now))

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal now
            for i, data in enumerate(frames, start=1):
                now = float(i)
                yield data if isinstance(data, bytes) else f"data: {data}\n\n".encode()
            now = 20.0  # connection cleanup must not affect latency

    async def execute():
        def respond(request):
            return httpx.Response(200, stream=Stream(), headers={"Content-Type": content_type})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await bench.one_request(client, "https://mock.invalid", {"max_tokens": 4})

    return asyncio.run(execute())


_EMPTY = '{"choices":[{"index":0,"text":"","finish_reason":null}]}'
_END = '{"choices":[{"index":0,"text":"x","finish_reason":"length"}]}'
_USAGE = '{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}'


@pytest.mark.parametrize(
    "frames",
    [
        [_END, _USAGE],
        [_END, _USAGE, "[DONE]", '{"error":"late"}'],
        [_END, _USAGE.replace(":4", ":0"), "[DONE]"],
        [_EMPTY, _USAGE, "[DONE]"],
        [_END, _USAGE, '{"error":"late"}', "[DONE]"],
    ],
)
def test_invalid_stream_is_not_measurement(monkeypatch, frames):
    result = _request(monkeypatch, frames)
    assert not result.ok and result.status == 200 and result.error
    summary = summarize([result], 1)
    assert summary["failed"] == 1 and summary["output_tokens_per_s"] == 0
    assert summary["ttft_ms"] is None and summary["tpot_ms"] is None


def test_visible_text_is_separate_from_choice_and_done(monkeypatch):
    r = _request(monkeypatch, [_EMPTY, _END, _USAGE, "[DONE]"])
    assert r.ok and r.ttft_s == 1 and r.first_text_s == 2 and r.e2e_s == 4
    assert r.tpot_s == pytest.approx(1 / 3)
    empty = _request(monkeypatch, [_END.replace('"x"', '""'), _USAGE, "[DONE]"])
    assert empty.ok and empty.first_text_s is None and empty.tpot_s is None
    summary = summarize([r, empty], 10)
    assert summary["first_text_ms"]["p50"] == 2000
    assert summary["first_text_samples"] == summary["tpot_samples"] == 1
    assert summary["completion_tokens_mean"] == 4


def test_coalesced_stream_uses_one_arrival_and_handles_unicode(monkeypatch):
    end = _END.replace('"x"', '"雪\u2028片"')
    wire = "".join(f"data: {data}\r\n\r\n" for data in (_EMPTY, end, _USAGE, "[DONE]")).encode()
    r = _request(monkeypatch, [wire])
    assert r.ok and r.first_text_s == r.ttft_s == r.e2e_s == 1
    assert r.tpot_s is None
    cut = wire.index("雪".encode()) + 1
    split = _request(monkeypatch, [wire[:cut], wire[cut:-1], wire[-1:]])
    assert split.ok and split.first_text_s == 2 and split.e2e_s == 2
    cr = _request(monkeypatch, [wire.replace(b"\r\n", b"\r")])
    assert cr.ok and cr.e2e_s == 1
    assert not _request(monkeypatch, [wire[:-2]]).ok
    assert not _request(monkeypatch, [wire], content_type="text/plain").ok


def test_conflicting_final_counts_fail(monkeypatch):
    end = _END[:-1] + ',"usage":{"prompt_tokens":3,"completion_tokens":2}}'
    assert not _request(monkeypatch, [end, _USAGE, "[DONE]"]).ok


def test_warmup_failure_reaches_cli_and_acceptance(monkeypatch, tmp_path):
    import asyncio
    import json

    from tools.accept.report import bench_succeeded
    from tools.bench import __main__ as cli
    from tools.bench import client as bench

    opts = BenchOptions(prompt_mode="token_ids", warmup=1)
    results = iter(
        [
            RequestResult(False, 200, "missing DONE"),
            RequestResult(True, 200, prompt_tokens=3, completion_tokens=2, ttft_s=0.1),
        ]
    )

    async def request(*args):
        return next(results)

    monkeypatch.setattr(bench, "one_request", request)
    level = asyncio.run(
        bench.run_level(
            None, "", "m", Workload("test", 3, 2, (1,), 1), 1, bench.PromptFactory(opts), opts
        )
    )
    assert level["warmup_errors"] == ["missing DONE"] and level["ok"] == 1 and level["failed"] == 0
    result = {"levels": [level]}
    assert not bench_succeeded(result)
    monkeypatch.setattr(cli, "run_bench", lambda *args: result)
    output = tmp_path / "report.json"
    assert (
        cli.main(["--base-url", "https://mock.invalid", "--model", "m", "--out", str(output)]) == 1
    )
    assert json.loads(output.read_text()) == result
