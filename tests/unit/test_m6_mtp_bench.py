"""Offline H3 harness checks, including invalid evidence and crossed trial orders."""

import json
from types import SimpleNamespace

import pytest
import torch

from tools.m6 import mtp_bench as bench

MODEL = SimpleNamespace(device=torch.device("cpu"), cfg=SimpleNamespace(vocab_size=100))
PROMPTS = {"short": [1, 2], "long": [3, 4, 5, 6]}


class _Draft:
    def propose(self, ids, hidden, max_tokens):
        return [7] * max_tokens


def _generate(model, ids, *, max_tokens, stop_ids, proposer, draft_length, packed):
    assert not packed
    assert model is MODEL and max_tokens == 6 and stop_ids == (99,)
    assert (proposer is None) == (draft_length == 0)
    proposed = len(proposer.propose(ids, None, draft_length)) if proposer else 0
    stop = ids == PROMPTS["short"]
    return SimpleNamespace(
        output_ids=[4, 5, 6, 99] if stop else [7] * 6,
        finish_reason="stop" if stop else "length",
        proposed=proposed,
        accepted=min(1, proposed),
        rounds=int(bool(proposed)),
        replayed=int(proposed > 1),
        target_calls=3,
    )


def _run(generate):
    return bench.benchmark(
        generate, MODEL, _Draft(), PROMPTS, max_tokens=6, stops=(99,), warmup=1, repeats=2
    )


def test_aggregation_and_alternation(monkeypatch):
    # Each clock call advances one ms. The timer around the drafter adds two calls.
    ticks = iter(range(0, 1000000000, 1000000))
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(ticks))
    report = _run(_generate)
    assert report["passed"] and not report["failures"]
    assert len(report["trials"]) == 24
    assert [r["draft_length"] for r in report["trials"] if r["case"] == "short"] == [
        3,
        2,
        1,
        0,
        0,
        1,
        2,
        3,
        3,
        2,
        1,
        0,
    ]
    off, one, two, three = report["summary"]
    assert off["requests"] == 4 and off["tokens"] == 20
    assert off["total_ms"] == 4 and off["tokens_per_second"] == 5000
    assert off["accepted_fraction"] is None and off["peak_allocated_bytes"] is None
    assert off["speedup_vs_off"] == 1 and off["extra_ms_vs_off"] == 0
    assert one["accepted_fraction"] == 1 and two["accepted_fraction"] == 0.5
    assert three["accepted_fraction"] == 1 / 3 and three["speedup_vs_off"] == 1 / 3
    assert three["latency_ms"] == {"p50": 3, "p95": 3}
    assert three["draft_host_ms"] == 4 and three["extra_ms_vs_off"] == 8
    assert three["target_calls"] == 12 and three["replayed"] == 4
    assert three["proposed"] == 12 and three["accepted"] == 4 and three["rounds"] == 4


@pytest.mark.parametrize("change", ["token", "termination", "warmup", "baseline"])
def test_mismatch_suppresses_speedup_for_whole_comparison(change):
    calls = 0

    def wrong(*args, **kw):
        nonlocal calls
        calls += 1
        result = _generate(*args, **kw)
        if change == "token" and kw["draft_length"] == 2:
            result.output_ids[0] = 8
        if change == "termination" and kw["draft_length"] == 1 and result.finish_reason == "stop":
            result.output_ids = [7] * 6
            result.finish_reason = "length"
        if change == "warmup" and calls == 1:
            result.output_ids[0] = 8
        if change == "baseline" and calls > 8 and kw["draft_length"] == 0:
            result.output_ids[0] = 8
        return result

    report = _run(wrong)
    assert not report["passed"] and report["failures"]
    assert all(
        s["speedup_vs_off"] is None and s["extra_ms_vs_off"] is None for s in report["summary"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_calls", 0),
        ("rounds", -1),
        ("accepted", True),
        ("proposed", 45),
        ("output_ids", [1, 99, 4, 99]),
        ("output_ids", [101, 99]),
        ("output_ids", []),
        ("finish_reason", "error"),
    ],
)
def test_invalid_result_fails_closed(field, value):
    def wrong(*args, **kw):
        result = _generate(*args, **kw)
        setattr(result, field, value)
        return result

    with pytest.raises(ValueError, match="invalid generation"):
        _run(wrong)


def test_cli_preserves_failure_and_rejects_unavailable_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--model-dir", str(tmp_path), "--device", "cuda"])
    assert exc.value.code == 2
    out = tmp_path / "trial" / "bench.json"
    monkeypatch.setattr(bench, "run", lambda *args: {"passed": False})
    assert bench.main(["--model-dir", str(tmp_path / "model"), "--output", str(out)]) == 1
    assert json.loads(out.read_text()) == {"passed": False}


def test_reject_wrong_size_and_bad_bounds(tiny_qwen3_8):
    with pytest.raises(ValueError, match="Qwen3.5-0.8B"):
        bench.run(tiny_qwen3_8, "cpu", 6, 0, 1)
    with pytest.raises(ValueError, match="repeats"):
        bench.run(tiny_qwen3_8, "cpu", 6, 0, 0)


def test_immediate_eos_does_not_count_as_a_measured_speedup():
    def no_work(*args, **kwargs):
        return SimpleNamespace(
            output_ids=[99],
            finish_reason="stop",
            proposed=0,
            accepted=0,
            target_calls=1,
            rounds=0,
            replayed=0,
        )

    report = _run(no_work)
    assert not report["passed"]
    assert [f["draft_length"] for f in report["failures"]] == [1, 2, 3]
    assert all(s["speedup_vs_off"] is None for s in report["summary"])


@pytest.mark.parametrize("packed", [False, True])
def test_tiny_mtp_and_verifier_match_ordinary_greedy(tmp_path, packed):
    from engine.core.greedy import greedy
    from engine.core.speculative import generate_speculative
    from engine.loader.safetensors import load_qwen3_8
    from engine.models.mtp import load_mtp
    from tests.unit.test_m6_mtp import _checkpoint

    _checkpoint(tmp_path)
    model, _ = load_qwen3_8(tmp_path, torch.float32)
    draft = load_mtp(tmp_path, model)
    report = bench.benchmark(
        generate_speculative,
        model,
        draft,
        PROMPTS,
        max_tokens=6,
        stops=model.cfg.eos_token_ids,
        warmup=0,
        repeats=1,
        packed=packed,
    )
    assert report["passed"], report["failures"]
    reference = {
        name: greedy(model, ids, 6, model.cfg.eos_token_ids) for name, ids in PROMPTS.items()
    }
    for row in report["trials"]:
        assert row["output_ids"] == reference[row["case"]]
    assert all(row["proposed"] > 0 for row in report["summary"][1:])


def test_packed_keeps_control_serial_and_rejects_divergence():
    def changed(*args, **kw):
        packed = kw["packed"]
        assert packed == (kw["draft_length"] > 0)
        kw["packed"] = False
        result = _generate(*args, **kw)
        if packed and kw["draft_length"] == 3:
            result.output_ids[0] = 9
        return result

    report = bench.benchmark(
        changed,
        MODEL,
        _Draft(),
        PROMPTS,
        max_tokens=6,
        stops=(99,),
        warmup=0,
        repeats=1,
        packed=True,
    )
    assert report["packed"] and not report["passed"]
    assert len(report["failures"]) == 2
    assert all(s["speedup_vs_off"] is None for s in report["summary"])
    assert all(row["packed"] == (row["draft_length"] > 0) for row in report["trials"])


def test_cli_protects_model_files_and_passes_packed(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    config = model / "config.json"
    config.write_text("original")
    alias = tmp_path / "alias"
    alias.symlink_to(model, target_is_directory=True)
    link = tmp_path / "symlink.json"
    link.symlink_to(config)
    cli = ["--model-dir", str(model), "--packed", "--output"]

    def run(*args):
        assert args[-1] is True
        return {"packed": True, "passed": True}

    monkeypatch.setattr(bench, "run", run)
    for invalid in (config, model / "nested" / "out.json", alias / "out.json", link):
        with pytest.raises(SystemExit) as exc:
            bench.main([*cli, str(invalid)])
        assert exc.value.code == 2
    assert not (model / "nested").exists()
    output = tmp_path / "bench.json"
    output.hardlink_to(config)
    assert bench.main([*cli, str(output)]) == 0
    assert json.loads(output.read_text())["packed"] is True
    assert config.read_text() == "original"
