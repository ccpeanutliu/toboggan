"""整條 M0 驗收流程的測試：假 server 代替 vLLM，tiny-config 模型代替真實權重。"""

from __future__ import annotations

import json
import socket
import tarfile
from pathlib import Path

from tests.conftest import fake_server_cmd, free_port
from tools.accept.__main__ import main
from tools.accept.gap_report import render
from tools.accept.preflight import check_bundle, check_weights
from tools.accept.server import error_lines
from tools.common.version import MANIFEST_FILE, VERSION_FILE, build_manifest, sha256_text

GOLDEN_PROMPTS = ["raw_short_en", "chat_hello", "chat_long_doc", "raw_long"]


def _server(name: str, port: int, *extra: str, **fields) -> str:
    lines = [
        "[[servers]]",
        f'name = "{name}"',
        'model = "tiny"',
        f'base_url = "http://127.0.0.1:{port}"',
        f"cmd = {json.dumps(fake_server_cmd(port, *extra))}",
        "poll_interval_s = 0.1",
        'meta = { engine = "fake", weights = "fp32", tp = 1 }',
    ]
    lines += [f"{k} = {json.dumps(v)}" for k, v in fields.items()]
    return "\n".join(lines) + "\n\n"


def _config(
    tmp_path: Path, model_path: Path, servers: str, dtypes=("fp32",), prompts=GOLDEN_PROMPTS
) -> Path:
    path = tmp_path / "m0.toml"
    path.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = {json.dumps(str(tmp_path / "work"))}\n'
        f"report_dir = {json.dumps(str(tmp_path / 'reports'))}\n\n"
        "[preflight]\nrequire_gpu = false\nhash_weights = true\n\n"
        "[bench]\nwarmup = 1\n"
        '[[bench.workloads]]\nname = "small"\ninput_tokens = 30\noutput_tokens = 8\nconcurrency = [1, 2]\nrequests = 4\n\n'
        f'[models.tiny]\npath = {json.dumps(str(model_path))}\nserved_name = "fake-model"\n'
        "bench_vocab_min = 1\nbench_vocab_max = 400\n\n"
        f'[models.tiny.golden]\ndtypes = {json.dumps(list(dtypes))}\ndevice_map = "cpu"\nmax_new_tokens = 8\n'
        f"prompts = {json.dumps(prompts)}\n"
        "[models.tiny.golden.thinking]\ndefault = {}\noff = { enable_thinking = false }\n"
        'low = { reasoning_effort = "low" }\n\n'
        '[models.tiny.fixtures]\nthinking_off = { enable_thinking = false }\nreasoning_efforts = ["low"]\n\n'
        + servers
    )
    return path


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _load_report(tmp_path: Path) -> tuple[dict, str]:
    (json_path,) = (tmp_path / "reports").glob("report-*-cpu-*.json")
    return json.loads(json_path.read_text()), json_path.with_suffix(".md").read_text()


def test_full_run_records_successes_and_failures(tiny_qwen3_8, tmp_path, monkeypatch):
    # 固定此整合測試的 GPU 環境，不因開發機恰有 nvidia-smi 而改變預期筆數。
    import shutil

    original_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd, *a, **kw: None if cmd == "nvidia-smi" else original_which(cmd, *a, **kw),
    )
    ok_port, broken_port, slow_port = free_port(), free_port(), free_port()
    servers = (
        _server("ok", ok_port)
        + _server("broken", broken_port, "--fail-start")
        + _server("slow", slow_port, "--ready-after", "999", ready_timeout_s=1.0, steps=["smoke"])
    )
    config = _config(tmp_path, tiny_qwen3_8, servers)
    assert main(["--config", str(config)]) == 1  # 有失敗項目時回 1

    report, markdown = _load_report(tmp_path)
    by_id = {r["id"]: r for r in report["results"]}
    status = {k: v["status"] for k, v in by_id.items()}

    # preflight：開發機上是 git checkout 所以 bundle 略過；沒有 GPU 且 require_gpu = false 所以 gpu 略過
    assert status["preflight.bundle"] in ("skip", "pass")
    assert status["preflight.gpu"] == "skip"
    assert status["preflight.imports"] == status["preflight.offline"] == "pass"
    weights = by_id["preflight.weights.tiny"]["detail"]
    assert status["preflight.weights.tiny"] == "pass"
    assert weights["model_type"] == "qwen3_5" and weights["shards"] == 1
    assert len(weights["sha256"]["model.safetensors"]) == 64

    # 正常的 server：四個步驟都通過
    assert [status[f"server.ok.{s}"] for s in ("start", "smoke", "bench", "fixtures")] == [
        "pass"
    ] * 4
    assert by_id["server.ok.start"]["detail"]["state"] == "ready"
    levels = by_id["server.ok.bench"]["detail"]["levels"]
    assert [(lv["workload"], lv["concurrency"], lv["ok"]) for lv in levels] == [
        ("small", 1, 4),
        ("small", 2, 4),
    ]
    assert by_id["server.ok.bench"]["detail"]["meta"]["server"] == "ok"
    fixtures = by_id["server.ok.fixtures"]["detail"]
    archive = tmp_path / "reports" / fixtures["archive"]
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert (
        "ok/chat_basic.json" in names
        and "ok/index.json" in names
        and "ok/metrics_after.txt" in names
    )
    assert fixtures["transport_errors"] == []

    # 啟動失敗的 server：記下 returncode 與錯誤訊息，後面的步驟略過
    broken = by_id["server.broken.start"]
    assert broken["status"] == "fail" and broken["detail"]["state"] == "exited"
    assert broken["detail"]["returncode"] == 1
    assert any("no kernel image" in line for line in broken["detail"]["error_lines"])
    assert status["server.broken.bench"] == "skip"

    # 一直沒有 ready 的 server：逾時，而且 process 要被收掉
    slow = by_id["server.slow.start"]
    assert slow["status"] == "fail" and slow["detail"]["state"] == "timeout"
    assert status["server.slow.smoke"] == "skip"
    assert not _port_open(slow_port) and not _port_open(ok_port)

    # golden：另開 process 跑，摘要檔放在報告旁邊
    golden = by_id["golden.tiny.fp32"]
    assert golden["status"] == "pass", golden["detail"]
    assert golden["detail"]["prompts_ok"] == 4 and golden["detail"]["problems"] == []
    assert golden["detail"]["n_tokens"]["chat_long_doc"] > 2048
    summary = json.loads((tmp_path / "reports" / golden["detail"]["summary_file"]).read_text())
    assert len(summary["prompts"]) == 4
    assert all(1 <= len(p["greedy_ids"]) <= 8 for p in summary["prompts"])  # 可能提早遇到 EOS
    assert (tmp_path / "work" / "golden" / "tiny" / "fp32" / "raw_long.safetensors").is_file()

    # 通過：imports、offline、weights、ok 的四個步驟、三個 server 的 stop、golden；失敗：broken 與 slow 的啟動
    # 略過的另外兩項：preflight.env（不在環境包的容器裡）與 preflight.docker（這裡的 server 不是用 docker 啟動）
    assert report["summary"] == {"pass": 11, "fail": 2, "skip": 8}
    assert status["preflight.env"] == status["preflight.docker"] == "skip"
    assert report["partial"] is False and report["finished_at"]
    assert all(status[f"server.{n}.stop"] == "pass" for n in ("ok", "broken", "slow"))
    assert by_id["server.ok.stop"]["detail"]["port_released"] is True
    assert report["milestone"] == "m0" and set(report["version"]) >= {"commit", "dirty", "source"}

    # Markdown 報告與 gap report 都要帶到關鍵資訊
    for needle in (
        "## vLLM 啟動結果",
        "## Baseline",
        "## Golden",
        "## 失敗項目的細節",
        "no kernel image",
        "timeout",
    ):
        assert needle in markdown, needle
    gap = render([report])
    assert "| broken | tiny | exited（returncode 1）" in gap and "| ok | small | 2 | 4 / 4 |" in gap


def test_preflight_failure_skips_everything_else(tmp_path):
    port = free_port()
    config = _config(tmp_path, tmp_path / "no-such-model", _server("ok", port))
    assert main(["--config", str(config)]) == 1
    report, markdown = _load_report(tmp_path)
    status = {r["id"]: r["status"] for r in report["results"]}
    assert status["preflight.weights.tiny"] == "fail"
    assert status["server.ok"] == "skip" and status["golden.tiny.fp32"] == "skip"
    assert not _port_open(port)
    assert "目錄不存在" in markdown


def test_only_filter_and_short_long_prompt_check(tiny_qwen3_8, tmp_path):
    """--only 只跑選到的項目；長 prompt 不夠長時 golden 要標成失敗。"""
    config = _config(tmp_path, tiny_qwen3_8, _server("ok", free_port()), prompts=["raw_short_en"])
    assert main(["--config", str(config), "--only", "golden"]) == 0
    report, _ = _load_report(tmp_path)
    status = {r["id"]: r["status"] for r in report["results"]}
    assert status["server.ok"] == "skip" and status["golden.tiny.fp32"] == "pass"

    # 把門檻以下的長度當成長 prompt：用 monkeypatch 太繞，直接檢查 digest 函式
    from tools.accept.pipeline import _golden_digest

    summary = json.loads(next((tmp_path / "reports").glob("golden-summary-*.json")).read_text())
    summary["prompts"][0] |= {"id": "raw_long", "n_tokens": 2048}
    problems, _ = _golden_digest(summary)
    assert any("raw_long 只有 2048 token" in p for p in problems)
    summary["prompts"][0] |= {"nonfinite": 3}
    assert any("NaN" in p for p in _golden_digest(summary)[0])


def test_bad_config_exits_with_2(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[run]\n")
    assert main(["--config", str(bad)]) == 2
    assert "設定檔錯誤" in capsys.readouterr().err


def test_check_bundle_verifies_an_unpacked_bundle(tmp_path):
    (tmp_path / "a.py").write_text("A = 1\n")
    manifest = build_manifest(tmp_path, ["a.py"])
    (tmp_path / MANIFEST_FILE).write_text(manifest)
    (tmp_path / VERSION_FILE).write_text(
        json.dumps({"commit": "a" * 40, "dirty": False, "tree_sha256": sha256_text(manifest)})
    )
    assert check_bundle(tmp_path)[0] == "pass"
    (tmp_path / "a.py").write_text("A = 2\n")
    status, detail = check_bundle(tmp_path)
    assert status == "fail" and detail["problems"] == ["內容被改過：a.py"]
    # 沒有 VERSION、也不是 git checkout：無法識別版本
    empty = tmp_path / "empty"
    empty.mkdir()
    assert check_bundle(empty)[0] == "fail"


def test_check_weights_compares_expected_hashes(tiny_qwen3_8, tmp_path):
    model = {"path": str(tiny_qwen3_8)}
    status, detail = check_weights("tiny", model, tmp_path, do_hash=True)
    assert status == "pass" and "沒有比對" in detail["note"]
    digest = detail["sha256"]["model.safetensors"]
    expected = tmp_path / "sums.txt"
    expected.write_text(f"{digest}  model.safetensors\n")
    assert (
        check_weights("tiny", model | {"expected_sha256_file": str(expected)}, tmp_path, True)[0]
        == "pass"
    )
    expected.write_text(f"{'0' * 64}  model.safetensors\n")
    status, detail = check_weights(
        "tiny", model | {"expected_sha256_file": str(expected)}, tmp_path, True
    )
    assert status == "fail" and detail["mismatched"] == ["model.safetensors"]
    assert check_weights("tiny", {"path": str(tmp_path / "nope")}, tmp_path, False)[0] == "fail"


def test_error_lines_picks_out_failures(tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "INFO starting\nINFO loading shard 1\nValueError: nvfp4 is not supported on sm80\nINFO bye\n"
    )
    assert error_lines(log) == ["ValueError: nvfp4 is not supported on sm80"]
    assert error_lines(tmp_path / "missing.log") == []


def test_stale_server_on_the_port_is_not_measured(fake_server, tiny_qwen3_8, tmp_path):
    """port 上留著別的 server 時，不能把它當成自己啟動的那一個去量。"""
    stale_url = fake_server()  # 模擬前一個組合沒關乾淨
    port = int(stale_url.rsplit(":", 1)[1])
    config = _config(tmp_path, tiny_qwen3_8, _server("second", port), dtypes=())
    assert main(["--config", str(config)]) == 1
    report, markdown = _load_report(tmp_path)
    by_id = {r["id"]: r for r in report["results"]}
    start = by_id["server.second.start"]
    assert start["status"] == "fail" and start["detail"]["state"] == "port_in_use"
    assert by_id["server.second.bench"]["status"] == "skip"
    assert "server.second.stop" not in by_id  # 沒有啟動任何 process
    assert "已經有 server 在聽" in markdown
    assert _port_open(port)  # 不是自己啟動的，不能去關它


def test_broken_stop_cmd_does_not_lose_the_report(tiny_qwen3_8, tmp_path):
    """stop_cmd 指向不存在的程式（例如沒有 docker 的機器）：報告照樣要出來，process 照樣要收掉。"""
    port = free_port()
    servers = _server(
        "ok",
        port,
        stop_cmd=["no-such-binary-xyz", "stop"],
        pre_cmd=["no-such-binary-xyz"],
        steps=["smoke"],
    )
    config = _config(tmp_path, tiny_qwen3_8, servers, dtypes=())
    assert main(["--config", str(config)]) == 0
    report, _ = _load_report(tmp_path)
    by_id = {r["id"]: r for r in report["results"]}
    assert by_id["server.ok.smoke"]["status"] == "pass"
    assert "FileNotFoundError" in by_id["server.ok.start"]["detail"]["pre_cmd"]["error"]
    stop = by_id["server.ok.stop"]
    assert stop["status"] == "pass" and "FileNotFoundError" in stop["detail"]["stop_cmd"]["error"]
    assert not _port_open(port)


def test_step_level_only_still_starts_the_server(tiny_qwen3_8, tmp_path):
    config = _config(tmp_path, tiny_qwen3_8, _server("ok", free_port()))
    assert main(["--config", str(config), "--only", "server.ok.bench"]) == 0
    report, _ = _load_report(tmp_path)
    status = {r["id"]: r["status"] for r in report["results"]}
    assert status["server.ok.start"] == "pass" and status["server.ok.bench"] == "pass"
    assert status["server.ok.smoke"] == status["server.ok.fixtures"] == "skip"
    assert status["golden.tiny.fp32"] == "skip"
    assert report["selection"]["only"] == ["server.ok.bench"]


def test_partial_rerun_keeps_the_earlier_report(tiny_qwen3_8, tmp_path):
    """只重跑一部分時，完整那一輪的報告不能被蓋掉。"""
    config = _config(
        tmp_path,
        tiny_qwen3_8,
        _server("ok", free_port(), steps=["smoke"]),
        prompts=["raw_short_en"],
    )
    assert main(["--config", str(config), "--skip", "golden"]) == 0
    import time

    time.sleep(1.1)  # 檔名的時間戳精度是秒
    assert main(["--config", str(config), "--only", "golden"]) == 0
    reports = sorted((tmp_path / "reports").glob("report-*-cpu-*.json"))
    assert len(reports) == 2
    first, second = (json.loads(p.read_text()) for p in reports)
    assert {r["id"]: r["status"] for r in first["results"]}["server.ok.smoke"] == "pass"
    assert {r["id"]: r["status"] for r in second["results"]}["golden.tiny.fp32"] == "pass"
    gap = render([first, second])
    assert gap.count("## cpu（") == 2 and "只跑 ['golden']" in gap


def test_progress_is_written_while_running(tiny_qwen3_8, tmp_path):
    """每完成一項就要能寫出部分報告，中途被終止時才不會什麼都沒留下。"""
    from tools.accept.pipeline import run_m0
    from tools.common.config import load_config

    config = _config(tmp_path, tiny_qwen3_8, _server("ok", free_port(), steps=["smoke"]), dtypes=())
    snapshots = []
    final = run_m0(
        load_config(config),
        config,
        tmp_path / "reports",
        [],
        [],
        on_progress=lambda r: snapshots.append((r["partial"], len(r["results"]))),
    )
    assert [n for _, n in snapshots] == list(range(1, len(final["results"]) + 1))
    assert all(partial for partial, _ in snapshots) and final["partial"] is False


def test_golden_is_recomputed_when_settings_change(tiny_qwen3_8, tmp_path):
    """resume 只沿用指紋相同的結果；改了設定就要重算，--no-resume 則一律重算。"""

    def run(max_new_tokens: int, *extra: str) -> dict:
        config = _config(tmp_path, tiny_qwen3_8, "", prompts=["raw_short_en"])
        config.write_text(
            config.read_text().replace("max_new_tokens = 8", f"max_new_tokens = {max_new_tokens}")
        )
        assert main(["--config", str(config), "--only", "golden", *extra]) == 0
        newest = max(
            (tmp_path / "reports").glob("report-*-cpu-*.json"), key=lambda p: p.stat().st_mtime_ns
        )
        report = json.loads(newest.read_text())
        return next(r for r in report["results"] if r["id"] == "golden.tiny.fp32")["detail"]

    import time

    assert run(8)["prompts_resumed"] == []
    time.sleep(1.1)
    assert run(8)["prompts_resumed"] == ["raw_short_en"]
    time.sleep(1.1)
    changed = run(4)
    assert changed["prompts_resumed"] == [] and changed["generated"]["raw_short_en"] <= 4
    time.sleep(1.1)
    assert run(4, "--no-resume")["prompts_resumed"] == []


def test_weights_rechecked_after_same_size_same_mtime_change(tmp_path):
    import os

    from tools.common.version import sha256_file

    shard = tmp_path / "model.safetensors"
    (tmp_path / "config.json").write_text("{}")
    shard.write_bytes(b"versionA")
    st = shard.stat()
    expected = tmp_path / "sums.txt"
    expected.write_text(f"{sha256_file(shard)}  {shard.name}\n")
    model = {"path": str(tmp_path), "expected_sha256_file": str(expected)}
    assert check_weights("tiny", model, tmp_path, True)[0] == "pass"
    shard.write_bytes(b"versionB")
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
    status, detail = check_weights("tiny", model, tmp_path, True)
    assert status == "fail" and detail["mismatched"] == [shard.name]
    assert detail["sha256"][shard.name] == sha256_file(shard)


def test_explicit_weight_manifest_cannot_be_silently_disabled(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"unverified")
    expected = tmp_path / "sums.txt"
    expected.write_text("0" * 64 + "  model.safetensors\n")
    model = {"path": str(tmp_path), "expected_sha256_file": str(expected)}
    assert check_weights("tiny", model, tmp_path, False)[0] == "fail"


def test_bad_fixtures_fail_acceptance_but_keep_diagnostics(tmp_path, monkeypatch):
    import httpx

    from tools.accept import pipeline

    def reject(self, request):
        return httpx.Response(500, json={"error": {"message": "failed"}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject)
    status, detail = pipeline._fixtures(
        {"run": {"gpu_label": "cpu"}},
        {"name": "mock", "cmd": ["unused"]},
        {"served_name": "tiny"},
        "https://audit.invalid",
        tmp_path,
        tmp_path,
        run_id="test",
    )
    assert status == "fail"
    assert detail["invalid"] and detail["transport_errors"] == []
    assert (tmp_path / detail["archive"]).is_file()
