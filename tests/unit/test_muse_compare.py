"""Replay evidence fixtures, not performance results from a real endpoint."""

from copy import deepcopy

import pytest

from tools.bench.muse_compare import compare
from tools.bench.muse_replay import TRACES, summarize, trace_sha256
from tools.common.version import sha256_text
from tools.golden.muse_prompts import TOKEN_COUNTS


def _report(scale):
    def sample(name, arrival, case):
        return {
            "id": name,
            "case_id": case,
            "arrival_ms": arrival,
            "dispatch_ms": arrival + 0.1,
            "prompt_tokens": TOKEN_COUNTS[case],
            "completion_tokens": 64,
            "output_sha256": sha256_text(case),
            "ok": True,
            "ttft_ms": 10.0 * scale,
            "first_text_ms": 12.0 * scale,
            "tpot_ms": scale,
            "latency_ms": 80.0 * scale,
            "chunks": 64,
        }

    return {
        "startup_s": 8 * scale,
        "peak_mib": 60000,
        "concurrency": 8,
        "trace_sha256": trace_sha256(8),
        "warmup": sample("warmup", 0, "raw_one_word"),
        "workloads": {
            name: summarize(
                [sample(f"{name}-{i}", arrival, case) for i, (arrival, case) in enumerate(trace)],
                2.0 * scale,
            )
            for name, trace in TRACES.items()
        },
    }


def _rounds(scales=(1.0, 1.2, 1.1)):
    return [
        {
            "order": ["vllm", "toboggan"] if i % 2 else ["toboggan", "vllm"],
            "toboggan": _report(scale),
            "vllm": _report(2.0),
        }
        for i, scale in enumerate(scales)
    ]


def test_median_ratios_and_latency_percentiles_are_separate():
    result = compare(_rounds())
    assert result["passed"] and result["decision"] == "meets_baseline"
    assert result["medians"]["toboggan"]["startup_s"] == pytest.approx(8.8)
    assert result["medians"]["vllm"]["peak_mib"] == 60000
    assert set(result["workloads"]) == {"chatbot", "rag", "batch"}
    for workload in result["workloads"].values():
        metrics = workload["metrics"]
        assert metrics["ttft_ms_p95"]["toboggan"] == pytest.approx(11)
        assert metrics["tpot_ms_p50"]["ratio"] == pytest.approx(1.1 / 2)
        assert metrics["output_tokens_per_s"]["ratio"] == pytest.approx(2 / 1.1)
        assert workload["completed_per_round"] == 8


@pytest.mark.parametrize(
    "scales,decision",
    [
        ((1.0, 2.5, 1.0), "undecided"),
        ((2.0, 2.0, 2.0), "meets_baseline"),
        ((3.0, 3.0, 4.0), "slower"),
    ],
)
def test_crossovers_do_not_become_a_win_by_median(scales, decision):
    result = compare(_rounds(scales))
    assert result["decision"] == decision
    assert result["passed"] == (decision == "meets_baseline")


def test_unsampled_tpot_is_not_imputed_from_other_streams():
    rounds = _rounds()
    level = rounds[-1]["vllm"]["workloads"]["rag"]
    level["requests"][0].update(tpot_ms=None, chunks=1)
    level.update(summarize(level["requests"], level["wall_s"]))
    result = compare(rounds)
    assert result["decision"] == "undecided" and not result["passed"]
    assert result["workloads"]["chatbot"]["decision"] == "meets_baseline"


def test_unequal_text_across_paired_runs_or_warmup_blocks_the_gate():
    rounds = _rounds()
    changed = deepcopy(rounds)
    for engine in ("vllm", "toboggan"):
        changed[1][engine]["workloads"]["rag"]["requests"][7]["output_sha256"] = "b" * 64
    result = compare(changed)
    assert result["decision"] == "output_mismatch" and not result["passed"]
    assert result["workloads"]["rag"]["different_output_ids"] == ["rag-7"]
    rounds[-1]["vllm"]["warmup"]["output_sha256"] = "0" * 64
    assert compare(rounds)["decision"] == "output_mismatch"


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "order",
        "concurrency",
        "trace",
        "failed",
        "failed_warmup",
        "id",
        "length",
        "arrival",
        "negative",
        "nan",
        "missing_output",
        "bad_tpot",
        "single_chunk",
        "forged",
        "count",
        "startup",
        "peak",
        "duplicate",
    ],
)
def test_bad_evidence_is_not_comparable(case):
    rounds = _rounds()
    item = rounds[-1]["toboggan"]
    level = item["workloads"]["batch"]
    row = level["requests"][0]
    if case == "missing":
        rounds.pop()
    elif case == "order":
        rounds[-1]["order"] = rounds[-2]["order"]
    elif case == "concurrency":
        item["concurrency"] = 2
    elif case == "trace":
        item["trace_sha256"] = "x"
    elif case == "failed":
        row["ok"] = False
    elif case == "failed_warmup":
        item["warmup"]["ok"] = False
    elif case == "id":
        row["case_id"] = "chat_zh"
    elif case == "length":
        row["completion_tokens"] = 63
    elif case == "arrival":
        row["arrival_ms"] = 17
    elif case == "negative":
        row["latency_ms"] = -1
    elif case == "nan":
        row["ttft_ms"] = float("nan")
    elif case == "missing_output":
        row["output_sha256"] = sha256_text("")
    elif case == "single_chunk":
        row["chunks"] = 1
    elif case == "bad_tpot":
        row["tpot_ms"] = 1e5
    elif case == "forged":
        level["output_tokens_per_s"] *= 1.2
    elif case == "count":
        level["requests"].pop()
    elif case == "startup":
        item["startup_s"] = True
    elif case == "peak":
        item["peak_mib"] = float("inf")
    elif case == "duplicate":
        level["requests"][1] = dict(row)
    with pytest.raises(ValueError):
        compare(rounds)
