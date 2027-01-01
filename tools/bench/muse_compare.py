"""Conservative comparison of matched, alternating Muse endpoint replays.

Hardware and binary provenance are checked by the launcher. This module checks
the observations against the frozen trace, and never authorizes deployment.
"""

import math
import re
from statistics import median

from tools.bench.muse_replay import OUTPUT_TOKENS, TRACES, summarize, trace_sha256
from tools.common.version import sha256_text
from tools.golden.muse_prompts import TOKEN_COUNTS

_ENGINES = ["toboggan", "vllm"]
_RATES = ("requests_per_s", "input_tokens_per_s", "output_tokens_per_s")
_LATENCIES = ("ttft_ms", "first_text_ms", "tpot_ms", "latency_ms")
_EPS = 1e-5  # ms, only for subtraction of timestamps from the same monotonic clock


def _number(value, *, zero=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not zero)
    ):
        raise ValueError("expected a finite positive measurement")
    return value


def _row(row, name, case, arrival, wall_ms=None):
    if (
        row["id"] != name
        or row["case_id"] != case
        or row["ok"] is not True
        or type(row["chunks"]) is not int
        or row["chunks"] < 1
        or (row["chunks"] == 1 and row["tpot_ms"] is not None)
        or type(row["arrival_ms"]) is not int
        or row["arrival_ms"] != arrival
        or type(row["prompt_tokens"]) is not int
        or row["prompt_tokens"] != TOKEN_COUNTS[case]
        or type(row["completion_tokens"]) is not int
        or row["completion_tokens"] != OUTPUT_TOKENS
        or not re.fullmatch("[0-9a-f]{64}", row["output_sha256"])
        or row["output_sha256"] == sha256_text("")
    ):
        raise ValueError(f"failed or inconsistent Muse request: {name}")
    latency = _number(row["latency_ms"])
    ttft = _number(row["ttft_ms"])
    first = _number(row["first_text_ms"])
    dispatch = _number(row["dispatch_ms"], zero=True)
    if not (
        arrival - _EPS <= dispatch <= arrival + ttft + _EPS
        and ttft <= first + _EPS
        and first <= latency + _EPS
    ):
        raise ValueError(f"inconsistent timing: {name}")
    if wall_ms is not None and arrival + latency > wall_ms + _EPS:
        raise ValueError(f"request exceeds workload duration: {name}")
    if (
        row["tpot_ms"] is not None
        and ttft + _number(row["tpot_ms"]) * (OUTPUT_TOKENS - 1) > latency + _EPS
    ):
        raise ValueError(f"invalid TPOT: {name}")


def _check(report, concurrency):
    if (
        type(report["concurrency"]) is not int
        or report["concurrency"] != concurrency
        or report["trace_sha256"] != trace_sha256(concurrency)
    ):
        raise ValueError("different concurrency or request trace")
    _number(report["startup_s"])
    _number(report["peak_mib"])
    _row(report["warmup"], "warmup", "raw_one_word", 0)
    if set(report["workloads"]) != set(TRACES):
        raise ValueError("incomplete Muse workload inventory")
    for name, trace in TRACES.items():
        data = report["workloads"][name]
        rows = data["requests"]
        wall = _number(data["wall_s"])
        if not isinstance(rows, list) or len(rows) != len(trace):
            raise ValueError(f"incomplete workload: {name}")
        for i, (row, (arrival, case)) in enumerate(zip(rows, trace, strict=True)):
            _row(row, f"{name}-{i}", case, arrival, wall * 1000)
        # Recompute from the individual samples, not the reported percentiles.
        recomputed = summarize(rows, wall)
        for metric, value in recomputed.items():
            if metric == "requests":
                continue
            if value != data[metric] or type(value) is not type(data[metric]):
                raise ValueError(f"inconsistent {name} summary: {metric}")
        if data["completed"] != len(trace) or data["success_rate"] != 1:
            raise ValueError(f"incomplete workload: {name}")


def _decision(outcomes):
    for status in ("output_mismatch", "slower", "undecided"):
        if status in outcomes:
            return status
    return "meets_baseline"


def _metric(values, higher):
    """Report paired medians. Overlapping run ranges require more evidence."""
    if any(v is None for v in values["toboggan"] + values["vllm"]):
        return {"decision": "undecided", "reason": "missing_samples"}
    for series in values.values():
        for v in series:
            _number(v)
    result = {engine: median(series) for engine, series in values.items()}
    candidate, base = values["toboggan"], values["vllm"]
    better, worse = (candidate, base) if higher else (base, candidate)
    if min(better) >= max(worse):
        decision = "meets_baseline"
    elif max(better) < min(worse):
        decision = "slower"
    else:
        decision = "undecided"
    return {**result, "ratio": result["toboggan"] / result["vllm"], "decision": decision}


def _workload(reports, name):
    samples = {engine: [r["workloads"][name] for r in runs] for engine, runs in reports.items()}
    observed = [s for group in samples.values() for s in group]
    mismatches = []
    for i in range(len(TRACES[name])):
        if len({s["requests"][i]["output_sha256"] for s in observed}) != 1:
            mismatches.append(f"{name}-{i}")
    metrics = {}
    for metric in _RATES:
        values = {engine: [s[metric] for s in runs] for engine, runs in samples.items()}
        metrics[metric] = _metric(values, True)
    for metric in _LATENCIES:
        for percentile in ("p50", "p95"):
            # A percentile built from only the surviving streams is not comparable.
            values = {
                engine: [
                    s[metric][percentile]
                    if all(r[metric] is not None for r in s["requests"])
                    else None
                    for s in runs
                ]
                for engine, runs in samples.items()
            }
            metrics[f"{metric}_{percentile}"] = _metric(values, False)
    decision = (
        "output_mismatch" if mismatches else _decision([m["decision"] for m in metrics.values()])
    )
    return {
        "decision": decision,
        "different_output_ids": mismatches,
        "metrics": metrics,
        "completed_per_round": len(TRACES[name]),
        "success_rate": 1.0,
    }


def _compare(rounds):
    if not isinstance(rounds, list) or len(rounds) < 3:
        raise ValueError("need at least three alternating paired replays")
    concurrency = rounds[0]["toboggan"]["concurrency"]
    if concurrency not in (1, 2, 4, 8):
        raise ValueError("unsupported Muse concurrency")
    reports = {engine: [] for engine in _ENGINES}
    previous = None
    for pair in rounds:
        if pair["order"] not in (_ENGINES, _ENGINES[::-1]) or pair["order"] == previous:
            raise ValueError("expected alternating engine order")
        previous = pair["order"]
        for engine in _ENGINES:
            _check(pair[engine], concurrency)
            reports[engine].append(pair[engine])
    workloads = {name: _workload(reports, name) for name in TRACES}
    warmup_matches = (
        len({r["warmup"]["output_sha256"] for runs in reports.values() for r in runs}) == 1
    )
    decision = (
        _decision([w["decision"] for w in workloads.values()])
        if warmup_matches
        else "output_mismatch"
    )
    return {
        "decision": decision,
        "passed": decision == "meets_baseline",
        "round_count": len(rounds),
        "concurrency": concurrency,
        "trace_sha256": trace_sha256(concurrency),
        "warmup_matches": warmup_matches,
        "medians": {
            engine: {
                "startup_s": median(r["startup_s"] for r in runs),
                "warmup_ms": median(r["warmup"]["latency_ms"] for r in runs),
                "peak_mib": median(r["peak_mib"] for r in runs),
            }
            for engine, runs in reports.items()
        },
        "workloads": workloads,
    }


def compare(rounds: list[dict]) -> dict:
    """Fail closed on incomplete evidence. The result is not a rollout approval."""
    try:
        return _compare(rounds)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed Muse replay evidence") from exc
