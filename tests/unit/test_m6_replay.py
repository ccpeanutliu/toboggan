"""M6-F: fixed arrivals, paired cache modes, measured hits and exact output gate."""

import json

import pytest

from tools.m6 import replay
from tools.m6.baseline import workloads


def test_all_a_inputs_once_and_rag_interleaves_short_and_long():
    jobs = replay.traces()
    assert tuple(jobs) == ("chatbot", "rag", "batch")
    used = [case for trace in jobs.values() for _, case in trace]
    assert len(used) == 24 and set(used) == {c for cases in workloads().values() for c in cases}
    for label, trace in jobs.items():
        delays = [delay for delay, _ in trace]
        assert len(trace) == 8 and delays == sorted(delays) and delays[0] == 0
        assert (delays[-1] == 0) == (label == "batch")
    assert [len(c.prompt_ids) > 2048 for _, c in jobs["rag"]] == [True, False] * 4


@pytest.mark.parametrize(
    "device,repeats,interval", [("mps", 1, 64), ("cpu", 0, 64), ("cpu", 1, 0), ("cpu", 1, 96)]
)
def test_invalid_protocol(device, repeats, interval):
    with pytest.raises(ValueError):
        replay.run(device, repeats, interval)


def test_token_stop_and_length_disagreements_are_not_speedups():
    row = {"name": "case", "output_ids": [5] * 8, "finish_reason": "length"}
    for changed, index in (
        ({"output_ids": [5, 4] + [5] * 6}, 1),
        ({"finish_reason": "stop"}, None),
        ({"output_ids": [5] * 7}, 7),
    ):
        [diff] = replay._differences([row | changed], [row])
        assert diff["first_difference_index"] == index
    with pytest.raises(ValueError):
        replay._differences([row | {"name": "different"}], [row])


def test_real_engine_batch_and_capacity_controls(monkeypatch):
    # Run one full eight-request profile on both CPU models. No timing threshold.
    burst = replay.traces()["batch"]
    monkeypatch.setattr(replay, "traces", lambda: {"batch": burst})
    report = replay.run("cpu", 1, 64)
    json.dumps(report, allow_nan=False)
    assert report["outputs_match"]
    assert set(report["models"]) == {"muse", "qwen3_8"}
    for results in report["models"].values():
        [run] = results["batch"]["runs"]
        assert tuple(run) == replay.MODES
        assert run["off"]["joint_decode_steps"] > 0
        assert (
            run["pressure"]["kv_pages"] == run["pressure_off"]["kv_pages"] < run["off"]["kv_pages"]
        )
        assert run["pressure_off"]["preemptions"] > 0
        assert run["warm"]["warmup_stats"]["saves"] > 0
        assert run["warm"]["prefix_stats"]["hits"] > 0
        assert run["warm"]["peak_snapshot_bytes"] > 0
        assert run["isolated"]["prefix_stats"]["hits"] == 0
        assert run["isolated"]["prefix_stats"]["lookups"] == 8
        for name, row in run.items():
            assert row["cuda_peak_allocated_bytes"] is None
            assert row["output_tokens_per_s"] == 64 / row["wall_s"]
            assert row["peak_cache_tensor_bytes"] == row["pool_bytes"] + row["peak_snapshot_bytes"]
            assert row["ttft_ms"]["p95"] >= row["ttft_ms"]["p50"] > 0
            assert not row["differences"]
            if name in ("off", "pressure_off"):
                assert (
                    row["entries"]
                    == row["prefix_stats"]["lookups"]
                    == row["peak_snapshot_bytes"]
                    == 0
                )
            for r, (_, case) in zip(row["requests"], burst, strict=True):
                assert r["name"] == case.name and r["finish_reason"] == "length"
                assert 0 <= r["wait_ms"] <= r["ttft_ms"] <= r["latency_ms"]
                assert len(r["output_ids"]) == 8


def test_range_includes_all_repeats_and_reversed_order(monkeypatch):
    calls = []

    def measure(model, trace, mode, interval):
        calls.append(mode)
        n = len(calls)
        ids = [1] * 8
        if n == 12:
            ids[4] = 2
        return {
            "requests": [{"name": "a", "finish_reason": "length", "output_ids": ids}],
            "prefix_stats": {"hits": 0},
            "ttft_ms": {"p95": n},
            "output_tokens_per_s": 10 * n,
        }

    monkeypatch.setattr(replay, "_measure", measure)
    result = replay.replay(None, replay.traces()["chatbot"], interval=64, repeats=2)
    assert calls == list(replay.MODES + replay.MODES[::-1])
    assert not result["outputs_match"]
    assert result["runs"][1]["off"]["differences"][0]["first_difference_index"] == 4
    assert result["ranges"]["off"]["ttft_p95_ms"] == {"min": 1, "median": 6.5, "max": 12}
