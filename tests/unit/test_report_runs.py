"""驗收報告、各輪產物與 gap report 的回歸測試。"""

import json
import tarfile
from unittest.mock import Mock

import pytest

from tests.unit.test_accept import _config, _server
from tools.accept import gap_report, pipeline
from tools.accept.report import render_markdown, report_stem, write_json, write_report
from tools.common.config import load_config


def _stub_server(monkeypatch):
    monkeypatch.setattr(
        pipeline.preflight, "check_gpu", lambda required: ("skip", {"required": required})
    )
    server = Mock(base_url="http://localhost", process=None)
    server.start.return_value = {"state": "started"}
    server.wait_ready.return_value = {"state": "ready"}
    server.alive.return_value = True
    monkeypatch.setattr(pipeline, "ManagedServer", Mock(return_value=server))
    return server


def test_same_second_runs_keep_separate_reports_and_artifacts(tmp_path, tiny_qwen3_8, monkeypatch):
    def record(base_url, model, profile, out_dir, meta):
        out_dir.mkdir(parents=True, exist_ok=True)
        index = [{"id": "chat_basic", "status": 200, "expect": "ok", "unexpected": False}]
        summary = {
            "meta": meta,
            "cases": 1,
            "unexpected": [],
            "invalid": [],
            "diagnostics": {},
            "warnings": [],
            "index": index,
        }
        (out_dir / "index.json").write_text(json.dumps(summary))
        return summary

    _stub_server(monkeypatch)
    monkeypatch.setattr(pipeline, "record", record)
    monkeypatch.setattr(pipeline, "_now", lambda: "2026-12-19T01:02:03+00:00")
    config = _config(
        tmp_path,
        tiny_qwen3_8,
        _server("ok", 8000, steps=["fixtures"]),
        prompts=["raw_short_en"],
    )
    directory = tmp_path / "reports"

    def execute():
        progress = []
        report = pipeline.run_m0(
            load_config(config),
            config,
            directory,
            [],
            [],
            on_progress=lambda r: progress.append((r.get("run_id"), write_json(r, directory))),
        )
        assert report["summary"]["fail"] == 0
        path, md = write_report(report, directory)
        return report, path, md, progress

    first = execute()
    original = {p: p.read_bytes() for p in directory.iterdir()}
    second = execute()
    for pattern in (
        "report-*-cpu-*.json",
        "report-*-cpu-*.md",
        "fixtures-*.tar.gz",
        "golden-summary-*.json",
    ):
        assert len(list(directory.glob(pattern))) == 2
    assert all(p.read_bytes() == data for p, data in original.items())
    assert first[0]["run_id"] != second[0]["run_id"]
    for report, path, md, progress in (first, second):
        run_id = report["run_id"]
        assert run_id and set(progress) == {(run_id, path)}
        assert json.loads(path.read_text()) == report
        assert run_id in path.name and run_id in md.read_text()
        details = {item["id"]: item["detail"] for item in report["results"]}
        archive = directory / details["server.ok.fixtures"]["archive"]
        summary = directory / details["golden.tiny.fp32"]["summary_file"]
        assert run_id in archive.name and run_id in summary.name
        with tarfile.open(archive) as tar:
            assert json.load(tar.extractfile("ok/index.json"))["meta"]["run_id"] == run_id
        assert json.loads(summary.read_text())["run_id"] == run_id


def _level(**changes):
    return {
        "workload": "small",
        "concurrency": 1,
        "requests": 2,
        "ok": 2,
        "failed": 0,
        "output_tokens_per_s": 123.4,
        "ttft_ms": {"p50": 5},
        "tpot_ms": None,
        "prompt_tokens_mean": 30,
    } | changes


def _report():
    return {
        "version": {"commit": "a" * 40},
        "gpu_label": "cpu",
        "config_file": "test.toml",
        "config_sha256": "b" * 64,
        "started_at": "2026-12-19T01:02:03+00:00",
        "finished_at": "2026-12-19T01:05:06+00:00",
        "summary": {"pass": 1, "fail": 0, "skip": 0},
        "results": [
            {
                "id": "server.ok.bench",
                "status": "pass",
                "seconds": 1,
                "detail": {"levels": [_level()]},
            }
        ],
    }


def test_legacy_report_and_filtered_run_are_distinguishable():
    legacy = _report()
    assert report_stem(legacy) == "report-aaaaaaaaaaaa-cpu-20261219T010203Z"
    assert "| ok | small | 1 | 2 / 2 |" in render_markdown(legacy)
    selected = _report() | {
        "run_id": "new-run",
        "selection": {"only": ["server.ok"], "skip": ["server.ok.smoke"], "no_resume": True},
    }
    gap = gap_report.render([legacy, selected])
    assert gap.count("| ok | small | 1 | 2 / 2 |") == 2
    assert "new-run" in gap and "只跑 ['server.ok']" in gap and "略過 ['server.ok.smoke']" in gap
    for text in (gap, render_markdown(selected)):
        assert "--only" in text and "--skip" in text and "--no-resume" in text
    selected["selection"]["only"] = []
    assert "略過 ['server.ok.smoke']" in gap_report.render([selected])


def test_failed_benchmark_does_not_hide_another_servers_success():
    report = _report()
    report["summary"]["fail"] = 1
    report["results"].append(report["results"][0] | {"id": "server.dead.bench", "status": "fail"})
    report["results"][-1]["detail"] = {"levels": [_level(ok=1, failed=1, errors=["HTTP 503"])]}
    gap = gap_report.render([report])
    assert "server.dead.bench" in gap and "HTTP 503" in gap
    assert "| ok | small | 1 | 2 / 2 |" in gap and "| dead | small |" not in gap


@pytest.mark.parametrize(
    "changes, status, detail",
    [
        ({"partial": True}, "pass", {}),
        ({"finished_at": None}, "pass", {}),
        ({}, "fail", {}),
        ({}, "skip", {}),
        ({}, "pass", {"server_died": True}),
        ({}, "pass", {"partial": True}),
        ({}, "pass", {"levels": []}),
        ({}, "pass", {"levels": [_level(ok=0, requests=0)]}),
        ({}, "pass", {"levels": [_level(ok=0, failed=2)]}),
        ({}, "pass", {"levels": [_level(ok=1)]}),
        ({}, "pass", {"levels": [_level(ttft_ms="broken")]}),
        ({}, "pass", {"levels": [_level(tpot_ms={"p50": float("inf")})]}),
        ({}, "pass", {"levels": [_level(prompt_tokens_mean="bad")]}),
        ({}, "pass", {"levels": [_level(output_tokens_per_s="unknown")]}),
        ({}, "pass", {"levels": [{"ok": 1, "requests": 1, "failed": 0, "output_tokens_per_s": 5}]}),
        ({}, "pass", {"levels": [_level(output_tokens_per_s=None)]}),
        ({}, "pass", {"levels": [_level(output_tokens_per_s=0)]}),
        ({}, "pass", {"levels": [_level(output_tokens_per_s=float("nan"))]}),
        ({}, "pass", {"levels": [_level(), _level(concurrency=2, ok=1, failed=1)]}),
    ],
)
def test_incomplete_benchmark_cannot_supply_a_baseline(changes, status, detail):
    report = _report() | changes
    bench = report["results"][0]
    bench["status"] = status
    bench["detail"].update(detail)
    gap = gap_report.render([report])
    assert "Baseline" not in gap and "| ok | small |" not in gap
    assert "## Baseline" not in render_markdown(report)


@pytest.mark.parametrize("levels", [[], [_level(ok=0, requests=0)], [_level(ok=1)]])
def test_empty_or_incomplete_measurements_fail_the_bench_step(tmp_path, monkeypatch, levels):
    _stub_server(monkeypatch)
    monkeypatch.setattr(pipeline, "run_bench", Mock(return_value={"levels": levels}))
    config = _config(tmp_path, tmp_path, _server("ok", 8000, steps=["bench"]))
    cfg = load_config(config)
    run = pipeline.Run([], [])
    pipeline.run_server(run, cfg, cfg["servers"][0], tmp_path, tmp_path)
    bench = next(item for item in run.results if item["id"] == "server.ok.bench")
    assert bench["status"] == "fail"
    assert bench["detail"]["levels"] == levels


def test_dead_server_is_failed_before_progress_is_published(tmp_path, monkeypatch):
    server = _stub_server(monkeypatch)
    server.alive.return_value = False
    monkeypatch.setattr(pipeline, "run_bench", Mock(return_value={"levels": [_level()]}))
    config = _config(tmp_path, tmp_path, _server("ok", 8000, steps=["bench", "fixtures"]))
    cfg = load_config(config)
    progress = []

    def observe():
        item = run.results[-1]
        progress.append((item["id"], item["status"], item["detail"].get("server_died")))

    run = pipeline.Run([], [], on_change=observe)
    pipeline.run_server(run, cfg, cfg["servers"][0], tmp_path, tmp_path)
    assert progress == [
        ("server.ok.start", "pass", None),
        ("server.ok.bench", "fail", True),
        ("server.ok.fixtures", "skip", None),
    ]


@pytest.mark.parametrize(
    ("step", "detail", "reason"),
    [
        ("preflight.weights.m", {"mismatched": ["model.safetensors"]}, "model.safetensors"),
        ("server.m.smoke", {"status": 500, "body": "server failure"}, "HTTP 500"),
    ],
)
def test_gap_report_keeps_failure_reason(step, detail, reason):
    report = _report()
    report["results"].append({"id": step, "status": "fail", "detail": detail})
    text = gap_report.render([report])
    assert step in text and reason in text


def test_bench_timing_coverage_and_warmup_failures():
    report = _report()
    detail = report["results"][0]["detail"]
    assert "舊版" in gap_report.render([report])
    assert "| 5.0 |" not in gap_report.render([report])
    detail["schema"] = 2
    level = detail["levels"][0]
    level.update(first_text_ms={"p50": 12}, first_text_samples=1, tpot_samples=0)
    for text in (render_markdown(report), gap_report.render([report])):
        assert "首個 choice" in text and "12.0 / 1" in text and "— / 0" in text
    level["warmup_errors"] = ["missing DONE"]
    assert "Baseline" not in render_markdown(report)
