"""Compare paired schema-2 reports only after workload and coverage checks.

Run the endpoints separately on the same hardware. A ratio above 1 means
higher throughput or longer latency, respectively. No deployment decision.
"""

import argparse
import json
import math
import re
from pathlib import Path

from tools.bench.workloads import SUITES


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(report):
    if report["schema"] != 2 or report["prompt_mode"] != "token_ids":
        raise ValueError("use schema 2 with token_ids to fix the input length")
    if report["options"]["ignore_eos"] is not True or not report["levels"]:
        raise ValueError("fixed output lengths and at least one level required")
    meta = report["meta"]
    for key in ("gpu", "dtype", "tp", "revision", "engine", "build"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(f"missing metadata: {key}")
    seen = set()
    for row in report["levels"]:
        key = (row["workload"], row["concurrency"])
        if key in seen:
            raise ValueError(f"duplicate level: {key}")
        seen.add(key)
        if row["lengths_match"] is not True or not re.fullmatch(
            "[a-f0-9]{64}", row["requests_sha256"]
        ):
            raise ValueError(f"missing request evidence or length mismatch: {key}")
        n = row["requests"]
        if not (
            type(n) is int
            and n >= row["concurrency"] > 0
            and row["ok"] == n
            and row["failed"] == 0
            and not row["warmup_errors"]
        ):
            raise ValueError(f"failed, empty or incomplete run: {key}")
        if (
            row["prompt_tokens_mean"] != row["input_tokens"]
            or row["completion_tokens_mean"] != row["output_tokens"]
        ):
            raise ValueError(f"usage mismatch: {key}")
        if (
            row["first_text_samples"] != n
            or row["tpot_samples"] != n
            or not positive(row["output_tokens_per_s"])
        ):
            raise ValueError(f"missing samples: {key}")
        if not positive(row["wall_s"]) or not math.isclose(
            row["output_tokens_per_s"] * row["wall_s"], n * row["output_tokens"]
        ):
            raise ValueError(f"throughput mismatch: {key}")
        for metric in ("ttft_ms", "first_text_ms", "tpot_ms", "e2e_s"):
            if (
                not row[metric]
                or not all(positive(row[metric].get(k)) for k in ("p50", "p99"))
                or row[metric]["p50"] > row[metric]["p99"]
            ):
                raise ValueError(f"invalid latency: {key} {metric}")


def ratio(left, right):
    return dict(reference=left, candidate=right, candidate_over_reference=right / left)


def compare(reference, candidate, *, suite=None):
    for report in [reference, candidate]:
        validate(report)
    if suite is not None:
        expected = [
            (w.name, c, w.input_tokens, w.output_tokens, w.num_requests(c))
            for w in SUITES[suite]
            for c in w.concurrency
        ]
        if [
            (r["workload"], r["concurrency"], r["input_tokens"], r["output_tokens"], r["requests"])
            for r in reference["levels"]
        ] != expected:
            raise ValueError(f"incomplete or different suite: {suite}")
    for key in ("model", "sampling", "options", "timing"):
        if not reference[key] or reference[key] != candidate[key]:
            raise ValueError(f"different {key}")
    for k in ("gpu", "dtype", "tp", "revision"):
        if reference["meta"][k] != candidate["meta"][k]:
            raise ValueError(f"different {k}")
    rows = []
    for a, b in zip(reference["levels"], candidate["levels"], strict=True):
        keys = (
            "workload",
            "concurrency",
            "input_tokens",
            "output_tokens",
            "requests",
            "requests_sha256",
        )
        if any(not a[k] or a[k] != b[k] for k in keys):
            raise ValueError("different workload or request order")
        metrics = {"output_tokens_per_s": ratio(a["output_tokens_per_s"], b["output_tokens_per_s"])}
        for metric in ("ttft_ms", "first_text_ms", "tpot_ms", "e2e_s"):
            for p in ("p50", "p99"):
                metrics[f"{metric}_{p}"] = ratio(a[metric][p], b[metric][p])
        rows.append({k: a[k] for k in keys} | dict(metrics=metrics))
    return dict(
        model=reference["model"],
        suite=suite,
        sampling=reference["sampling"],
        options=reference["options"],
        timing=reference["timing"],
        reference=reference["meta"],
        candidate=candidate["meta"],
        levels=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.reference.read_text()),
            json.loads(args.candidate.read_text()),
            suite=args.suite,
        )
        output = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError) as exc:
        parser.error(f"incompatible reports: {exc}")
    print(output)


if __name__ == "__main__":
    main()
