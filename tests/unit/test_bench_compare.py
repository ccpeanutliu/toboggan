import asyncio
import hashlib
import json
from copy import deepcopy

import pytest

from tools.bench import __main__ as cli
from tools.bench import client
from tools.bench.compare import compare
from tools.bench.workloads import SUITES, Workload


@pytest.fixture
def report(monkeypatch):
    sent = []

    async def request(_, url, body):
        sent.append(body)
        return client.RequestResult(
            True,
            200,
            prompt_tokens=len(body["prompt"]),
            completion_tokens=body["max_tokens"],
            ttft_s=0.02,
            first_text_s=0.03,
            tpot_s=0.01,
            e2e_s=0.1,
        )

    monkeypatch.setattr(client, "one_request", request)
    meta = dict(gpu="test", tp="1", revision="abc", dtype="bf16", engine="a", build="1")
    result = client.run_bench(
        "http://mock.invalid",
        "m",
        SUITES["proxy"],
        client.BenchOptions(prompt_mode="token_ids", warmup=2),
        meta,
    )
    for row in result["levels"]:
        size = row["requests"] + 2
        plan = b"".join(
            json.dumps(b, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for b in sent[:size]
        )
        assert row["requests_sha256"] == hashlib.sha256(plan).hexdigest()
        del sent[:size]
    assert not sent
    return result


def test_compare_paired_reports(report):
    candidate = deepcopy(report)
    candidate["meta"].update(engine="b", build="2")
    row = candidate["levels"][0]
    row["wall_s"] /= 2
    row["output_tokens_per_s"] *= 2
    row["ttft_ms"]["p50"] /= 4
    diff = compare(report, candidate, suite="proxy")
    metrics = diff["levels"][0]["metrics"]
    assert metrics["output_tokens_per_s"]["candidate_over_reference"] == 2
    assert metrics["ttft_ms_p50"]["candidate_over_reference"] == 0.25
    assert [r["workload"] for r in diff["levels"]] == ["chatbot", "rag", "batch"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("warmup_errors", ["error"]),
        ("ok", 1),
        ("failed", 1),
        ("lengths_match", False),
        ("requests_sha256", "0" * 64),
        ("first_text_samples", 0),
        ("tpot_samples", 0),
        ("wall_s", float("nan")),
        ("completion_tokens_mean", 0),
        ("ttft_ms", {"p50": 3, "p99": 1}),
        ("tpot_ms", None),
        ("output_tokens_per_s", 42),
    ],
)
def test_reject_incomplete_or_mismatched_measurements(report, field, value):
    other = deepcopy(report)
    other["levels"][0][field] = value
    with pytest.raises(ValueError):
        compare(report, other)


@pytest.mark.parametrize(
    "field",
    ["revision", "gpu", "dtype", "tp", "model", "sampling", "timing", "options", "prompt_mode"],
)
def test_reject_different_conditions(report, field):
    other = deepcopy(report)
    (other if field in other else other["meta"])[field] = (
        {"ignore_eos": True} if field == "options" else "other"
    )
    with pytest.raises(ValueError):
        compare(report, other)


def test_reject_missing_both_sides_and_duplicates(report):
    report["levels"].pop()
    with pytest.raises(ValueError, match="suite"):
        compare(report, report, suite="proxy")
    report["levels"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        compare(report, report)


def test_lengths_checked_per_request(monkeypatch):
    counts = iter([3, 5])

    async def request(*args):
        return client.RequestResult(True, 200, prompt_tokens=next(counts), completion_tokens=2)

    monkeypatch.setattr(client, "one_request", request)
    opts = client.BenchOptions(prompt_mode="token_ids", warmup=0)
    row = asyncio.run(
        client.run_level(
            None, "", "m", Workload("x", 4, 2, (1,), 2), 1, client.PromptFactory(opts), opts
        )
    )
    assert row["prompt_tokens_mean"] == 4 and not row["lengths_match"]


def test_cli_preset(monkeypatch, tmp_path):
    def run(url, model, workloads, opts, meta):
        assert workloads == SUITES["service"]
        assert opts.prompt_mode == "token_ids" and opts.ignore_eos
        return {"levels": [dict(failed=0, ok=1, warmup_errors=[], lengths_match=False)]}

    monkeypatch.setattr(cli, "run_bench", run)
    args = [
        "--base-url",
        "http://mock.invalid",
        "--model",
        "m",
        "--suite",
        "service",
        "--out",
        str(tmp_path / "a.json"),
    ]
    assert cli.main(args) == 1
    for invalid in (
        ["--custom", "x:4:3:1"],
        ["--workloads", "x"],
        ["--prompt-mode", "auto"],
        ["--no-ignore-eos"],
    ):
        with pytest.raises(SystemExit):
            cli.main(args + invalid)
