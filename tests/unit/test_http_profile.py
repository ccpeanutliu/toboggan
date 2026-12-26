"""M3.5-E2h：用真實 Uvicorn 串流驗證量測，時間差只在固定時間戳上斷言。"""

import json

import pytest

from engine.server.async_engine import AsyncEngine, RequestTimes
from tools import http_profile
from tools.bench.client import RequestResult


def test_timing_boundaries():
    t = RequestTimes(arrival=0.0, first_scheduled=0.002, first_token=0.007, finished=0.011)
    result = RequestResult(True, ttft_s=0.012, first_text_s=0.014, e2e_s=0.020)
    assert http_profile._timings(t, result, 0.001) == pytest.approx(
        {
            "encode_ms": 1,
            "queue_ms": 2,
            "engine_ttft_ms": 7,
            "inference_ms": 9,
            "engine_e2e_ms": 11,
            "http_first_choice_ms": 12,
            "http_first_text_ms": 14,
            "http_done_ms": 20,
        }
    )
    result.first_text_s = None
    metrics = http_profile._timings(t, result, None)
    assert metrics["encode_ms"] is None and metrics["http_first_text_ms"] is None


@pytest.mark.parametrize("first", [None, 0.001, 0.012])
def test_invalid_engine_time(first):
    t = RequestTimes(arrival=0.0, first_scheduled=0.002, first_token=first, finished=0.011)
    with pytest.raises(RuntimeError, match="引擎時間戳"):
        http_profile._timings(t, RequestResult(True, ttft_s=0.01, e2e_s=0.02), None)


@pytest.mark.parametrize("first_text", [0.009, 0.021])
def test_invalid_http_time(first_text):
    t = RequestTimes(arrival=0.0, first_scheduled=0.0, first_token=0.005, finished=0.005)
    result = RequestResult(True, ttft_s=0.01, first_text_s=first_text, e2e_s=0.02)
    with pytest.raises(RuntimeError, match="HTTP 時間戳"):
        http_profile._timings(t, result, None)


def test_http_same_tokens(tiny_qwen3_8, monkeypatch, capsys):
    requests = []
    original = http_profile.one_request

    async def record(client, url, body):
        requests.append((body["seed"], isinstance(body["prompt"], str)))
        return await original(client, url, body)

    monkeypatch.setattr(http_profile, "one_request", record)
    http_profile.main(
        [
            "--model-dir",
            str(tiny_qwen3_8),
            "--prompt-tokens",
            "5",
            "--max-tokens",
            "2",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--seed",
            "0",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert str(tiny_qwen3_8) not in str(report)
    assert requests == [
        (seed, text) for seed in (None, 0) for text in (False, True) for _ in range(3)
    ]
    assert [r["mode"] for r in report["rows"]] == ["greedy", "sample"]
    for row in report["rows"]:
        assert len(row["direct_generate_ms"]) == 2
        assert all(ms > 0 for ms in row["direct_generate_ms"])
        for path in ("http_ids", "http_text"):
            assert len(row[path]) == 2
            for sample in row[path]:
                assert (sample["encode_ms"] is None) == (path == "http_ids")
                assert sample["queue_ms"] + sample["inference_ms"] == pytest.approx(
                    sample["engine_e2e_ms"]
                )
                assert (
                    0 <= sample["queue_ms"] <= sample["engine_ttft_ms"] <= sample["engine_e2e_ms"]
                )
                assert 0 <= sample["http_first_choice_ms"] <= sample["http_done_ms"]


@pytest.mark.parametrize("fault", ["stream", "usage", "output"])
def test_invalid_http_aborts_report_and_stops_server(fault, tiny_qwen3_8, monkeypatch, capsys):
    original = http_profile.one_request
    engines = []
    stop = AsyncEngine.stop

    def track_stop(self):
        stop(self)
        engines.append(self)

    async def broken(client, url, body):
        if fault == "stream":
            return RequestResult(False, 500, "failed")
        result = await original(client, url, body)
        result.prompt_tokens = 99
        return result

    if fault == "output":
        direct = http_profile.measure_direct

        def wrong_ids(*args, **kwargs):
            times, ids = direct(*args, **kwargs)
            return times, [-1] * len(ids)

        monkeypatch.setattr(http_profile, "measure_direct", wrong_ids)
    else:
        monkeypatch.setattr(http_profile, "one_request", broken)
    monkeypatch.setattr(AsyncEngine, "stop", track_stop)
    errors = {"stream": "串流失敗", "usage": "usage", "output": "輸出 token IDs"}
    with pytest.raises(RuntimeError, match=errors[fault]):
        http_profile.main(
            [
                "--model-dir",
                str(tiny_qwen3_8),
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--max-tokens",
                "1",
            ]
        )
    assert capsys.readouterr().out == ""
    assert len(engines) == 1 and not engines[0]._thread.is_alive()
    engines[0].engine.cache.check_idle()
