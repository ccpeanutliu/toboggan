"""M0 的驗收流程：preflight → 每個 vLLM 啟動組合（啟動、smoke、bench、fixture）→ golden。

單項失敗不中斷，全部跑完再出報告；只有 preflight 失敗會讓後面全部跳過。
每一項的結果都是 {id, status, seconds, detail}，status 是 pass / fail / skip。
每完成一項就呼叫 on_progress，讓呼叫端把到目前為止的結果寫進報告檔：一趟要跑好幾個小時，
中途被終止時不能什麼都沒留下。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

from tools.accept import preflight
from tools.accept.report import bench_succeeded
from tools.accept.server import ManagedServer, error_lines, tail
from tools.bench.client import BenchOptions, run_bench
from tools.bench.workloads import from_config, select
from tools.common.config import SERVER_STEPS
from tools.common.version import REPO_ROOT, read_version, sha256_file
from tools.golden.generate import EXIT_PROMPT_FAILED
from tools.golden.prompts import LONG_PROMPT_IDS, QSA_BUDGET_TOKENS
from tools.record.recorder import record

StepFn = Callable[[], tuple[str, dict]]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Run:
    def __init__(
        self, only: list[str], skip: list[str], on_change: Callable[[], None] | None = None
    ):
        self.run_id = uuid4().hex
        self.only = only
        self.skip_prefixes = skip
        self.on_change = on_change
        self.results: list[dict] = []

    def selected(self, step_id: str) -> bool:
        if any(step_id.startswith(p) for p in self.skip_prefixes):
            return False
        return not self.only or any(step_id.startswith(p) for p in self.only)

    def group_selected(self, group_id: str) -> bool:
        """群組（一個 server 的所有步驟）要不要跑：--only 選到群組本身，或選到它底下的任何一步。"""
        if any(group_id.startswith(p) for p in self.skip_prefixes):
            return False
        return not self.only or any(
            group_id.startswith(p) or p.startswith(group_id + ".") for p in self.only
        )

    def skip(self, step_id: str, reason: str) -> dict:
        return self._add(step_id, "skip", 0.0, {"reason": reason})

    def step(
        self,
        step_id: str,
        fn: StepFn,
        on_fail: Callable[[], dict] | None = None,
        *,
        server_alive: Callable[[], bool] | None = None,
    ) -> dict:
        started = time.time()
        try:
            status, detail = fn()
        except Exception as exc:  # noqa: BLE001 單項失敗不中斷
            status = "fail"
            detail = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
            }
        # 在寫進度報告前確認 process 仍在，否則不能採信這一步的結果。
        if server_alive is not None and not server_alive():
            status = "fail"
            detail["server_died"] = True
        if status == "fail" and on_fail is not None:
            detail = detail | on_fail()
        return self._add(step_id, status, time.time() - started, detail)

    def _add(self, step_id: str, status: str, seconds: float, detail: dict) -> dict:
        item = {"id": step_id, "status": status, "seconds": round(seconds, 1), "detail": detail}
        self.results.append(item)
        print(f"[accept] {status.upper():4s} {step_id} ({item['seconds']} 秒)", flush=True)
        if self.on_change is not None:
            self.on_change()
        return item


def _smoke(base_url: str, served_name: str) -> tuple[str, dict]:
    started = time.time()
    with httpx.Client(trust_env=False) as client:
        models = client.get(base_url + "/v1/models", timeout=60.0)
        body = {
            "model": served_name,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 32,
            "temperature": 0,
        }
        response = client.post(base_url + "/v1/chat/completions", json=body, timeout=600.0)
    detail = {
        "models_status": models.status_code,
        "models_body": models.text[:1000],
        "status": response.status_code,
        "body": response.text[:3000],
        "elapsed_s": round(time.time() - started, 2),
    }
    ok = response.status_code == 200 and bool(response.json().get("choices"))
    return ("pass" if ok else "fail"), detail


def _bench(cfg: dict, spec: dict, model: dict, base_url: str) -> tuple[str, dict]:
    bench_cfg = cfg.get("bench", {})
    workloads = select(from_config(bench_cfg.get("workloads")), spec.get("bench_workloads"))
    opts = BenchOptions(
        vocab_min=int(model.get("bench_vocab_min", BenchOptions.vocab_min)),
        vocab_max=int(model.get("bench_vocab_max", BenchOptions.vocab_max)),
        warmup=int(bench_cfg.get("warmup", BenchOptions.warmup)),
        request_timeout_s=float(bench_cfg.get("request_timeout_s", BenchOptions.request_timeout_s)),
        prompt_mode=bench_cfg.get("prompt_mode", BenchOptions.prompt_mode),
    )
    meta = {"server": spec["name"], "gpu_label": cfg["run"]["gpu_label"]} | spec.get("meta", {})
    result = run_bench(base_url, model["served_name"], workloads, opts, meta)
    return ("pass" if bench_succeeded(result) else "fail"), result


def _fixtures(
    cfg: dict, spec: dict, model: dict, base_url: str, work_dir: Path, report_dir: Path, run_id: str
) -> tuple[str, dict]:
    out_dir = work_dir / "fixtures" / run_id / spec["name"]
    meta = {
        "server": spec["name"],
        "gpu_label": cfg["run"]["gpu_label"],
        "cmd": spec["cmd"],
        "run_id": run_id,
    }
    summary = record(base_url, model["served_name"], model.get("fixtures", {}), out_dir, meta=meta)
    # fixture 是小型文字檔，打包放在報告旁邊一起帶出，之後解到 tests/conformance/fixtures/
    archive = report_dir / f"fixtures-{spec['name']}-{run_id}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out_dir, arcname=spec["name"])
    transport_errors = [i["id"] for i in summary["index"] if i["status"] is None]
    detail = {
        "cases": summary["cases"],
        "unexpected": summary["unexpected"],
        "invalid": summary["invalid"],
        "diagnostics": summary["diagnostics"],
        "warnings": summary["warnings"],
        "transport_errors": transport_errors,
        "status_by_case": {i["id"]: i["status"] for i in summary["index"]},
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256_file(archive),
    }
    ok = summary["cases"] > 0 and not summary["invalid"] and not transport_errors
    return ("pass" if ok else "fail"), detail


def run_server(run: Run, cfg: dict, spec: dict, work_dir: Path, report_dir: Path) -> None:
    sid = f"server.{spec['name']}"
    steps = list(spec.get("steps", SERVER_STEPS))
    if not run.group_selected(sid):
        run.skip(sid, "未選取")
        return
    model = cfg["models"][spec["model"]]
    log_path = work_dir / "logs" / f"{spec['name']}.log"
    server = ManagedServer(spec, log_path)

    def server_log() -> dict:
        return {"error_lines": error_lines(log_path), "log_tail": tail(log_path)}

    def start() -> tuple[str, dict]:
        detail = {
            "cmd": spec["cmd"],
            "env": spec.get("env", {}),
            "meta": spec.get("meta", {}),
            "model": spec["model"],
        }
        launched = server.start()
        if launched["state"] == "port_in_use":
            return "fail", detail | launched | {
                "error": f"{spec['base_url']} 已經有 server 在聽，沒有啟動。"
                "可能是前一個組合或前一次執行留下來的；不清掉的話會量到別的 server。"
            }
        state = server.wait_ready()
        return ("pass" if state["state"] == "ready" else "fail"), detail | launched | state

    actions: dict[str, StepFn] = {
        "smoke": lambda: _smoke(server.base_url, model["served_name"]),
        "bench": lambda: _bench(cfg, spec, model, server.base_url),
        "fixtures": lambda: _fixtures(
            cfg, spec, model, server.base_url, work_dir, report_dir, run.run_id
        ),
    }
    try:
        started = run.step(f"{sid}.start", start, on_fail=server_log)
        dead_reason = None if started["status"] == "pass" else "server 沒有啟動"
        for name in steps:
            step_id = f"{sid}.{name}"
            if dead_reason is not None:
                run.skip(step_id, dead_reason)
            elif not run.selected(step_id):
                run.skip(step_id, "未選取")
            else:
                item = run.step(
                    step_id, actions[name], on_fail=server_log, server_alive=server.alive
                )
                if item["detail"].get("server_died"):
                    dead_reason = "server process 在上一步期間結束了"
    finally:
        stopped = server.stop()
        if server.process is not None:
            # port 沒放掉的話，下一個組合會啟動失敗；在這裡先標出來
            run.step(
                f"{sid}.stop",
                lambda: ("pass" if stopped.get("port_released") else "fail", stopped),
            )


def _golden_digest(summary: dict) -> tuple[list[str], dict]:
    prompts = summary["prompts"]
    ok = [p for p in prompts if p.get("status") == "ok"]
    problems = [f"{p['id']}: {p.get('error')}" for p in prompts if p.get("status") != "ok"]
    nonfinite = {p["id"]: p["nonfinite"] for p in ok if p["nonfinite"]}
    if nonfinite:
        problems.append(f"有 NaN 或 Inf：{nonfinite}")
    tokens = {p["id"]: p["n_tokens"] for p in ok}
    for pid in LONG_PROMPT_IDS:
        if pid in tokens and tokens[pid] <= QSA_BUDGET_TOKENS:
            problems.append(
                f"{pid} 只有 {tokens[pid]} token，沒有超過 {QSA_BUDGET_TOKENS}，不會觸發 QSA 的 block 選擇"
            )
    digest = {
        "prompts_ok": len(ok),
        "prompts_failed": len(prompts) - len(ok),
        # 沿用之前結果的 prompt（指紋相同才會沿用）
        "prompts_resumed": [p["id"] for p in ok if p.get("resumed")],
        "n_tokens": tokens,
        "generated": {p["id"]: len(p["greedy_ids"]) for p in ok},
        # greedy 與整段 forward 不一致的 prompt：HF 自己的兩條路徑在這個 dtype 下就有分歧
        "teacher_forced_mismatch": {
            p["id"]: p["teacher_forced"]
            for p in ok
            if p["teacher_forced"] and p["teacher_forced"]["mismatches"]
        },
        "min_margin": {
            p["id"]: p["teacher_forced"]["min_margin"] for p in ok if p["teacher_forced"]
        },
    }
    for key in (
        "model_class",
        "tokenizer_class",
        "num_layers",
        "final_module",
        "devices",
        "kernels",
        "loading",
        "generation_defaults",
        "packages",
        "config_sha256",
        "seconds",
    ):
        digest[key] = summary.get(key)
    return problems, digest


def run_golden(
    run: Run,
    cfg: dict,
    cfg_path: Path,
    name: str,
    dtype: str,
    work_dir: Path,
    report_dir: Path,
    no_resume: bool,
) -> None:
    from tools.golden.generate import summarize

    gid = f"golden.{name}.{dtype}"
    if not run.selected(gid):
        run.skip(gid, "未選取")
        return
    golden = cfg["models"][name].get("golden", {})
    out_dir = work_dir / "golden" / name / dtype
    log_path = work_dir / "logs" / f"golden-{name}-{dtype}.log"

    def fn() -> tuple[str, dict]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        # 上一輪的 manifest 不能留著：子 process 還沒開始就死掉時，會被誤讀成這一輪的結果
        manifest_path.unlink(missing_ok=True)
        env = dict(os.environ)
        if devices := golden.get("cuda_visible_devices"):
            env["CUDA_VISIBLE_DEVICES"] = str(devices)
        cmd = [sys.executable, "-m", "tools.golden", "--config", str(cfg_path.resolve())]
        cmd += ["--model", name, "--dtype", dtype]
        if no_resume:
            cmd.append("--no-resume")
        # 另開 process：OOM 或 crash 不會拖垮整個驗收，結束後 GPU 記憶體也會完全釋放
        with log_path.open("wb") as log:
            try:
                code = subprocess.run(
                    cmd,
                    cwd=REPO_ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=float(golden.get("timeout_s", 6 * 3600)),
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        detail: dict = {"returncode": code, "out_dir": str(out_dir)}
        # 0：全部成功；EXIT_PROMPT_FAILED：有 prompt 失敗但 manifest 完整。其他都代表沒有跑完
        if code not in (0, EXIT_PROMPT_FAILED) or not manifest_path.is_file():
            return "fail", detail | {"error": "golden 沒有跑完，沒有 manifest"}
        summary = summarize(json.loads(manifest_path.read_text()))
        summary["run_id"] = run.run_id
        summary_path = report_dir / f"golden-summary-{name}-{dtype}-{run.run_id}.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        problems, digest = _golden_digest(summary)
        detail |= digest | {"problems": problems, "summary_file": summary_path.name}
        return ("fail" if problems or code != 0 else "pass"), detail

    run.step(gid, fn, on_fail=lambda: {"log_tail": tail(log_path)})


def run_m0(
    cfg: dict,
    cfg_path: Path,
    report_dir: Path,
    only: list[str],
    skip: list[str],
    no_resume: bool = False,
    on_progress: Callable[[dict], None] | None = None,
) -> dict:
    started_at = _now()
    version = read_version()

    def assemble(finished: bool) -> dict:
        counts = {s: sum(r["status"] == s for r in run.results) for s in ("pass", "fail", "skip")}
        return {
            "schema": 2,
            "run_id": run.run_id,
            "milestone": "m0",
            "version": version,
            "gpu_label": cfg["run"]["gpu_label"],
            "config_file": cfg_path.name,
            "config_sha256": sha256_file(cfg_path),
            "selection": {"only": only, "skip": skip, "no_resume": no_resume},
            "started_at": started_at,
            "finished_at": _now() if finished else None,
            "partial": not finished,
            "summary": counts,
            "results": run.results,
        }

    run = Run(only, skip, on_change=(lambda: on_progress(assemble(False))) if on_progress else None)
    work_dir = Path(cfg["run"]["work_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    pre = cfg.get("preflight", {})

    run.step("preflight.bundle", preflight.check_bundle)
    run.step("preflight.env", preflight.check_env)
    run.step("preflight.gpu", lambda: preflight.check_gpu(bool(pre.get("require_gpu", True))))
    run.step("preflight.imports", preflight.check_imports)
    run.step("preflight.offline", preflight.check_offline)
    run.step("preflight.docker", lambda: preflight.check_docker(cfg.get("servers", [])))
    for name, model in cfg["models"].items():
        run.step(
            f"preflight.weights.{name}",
            lambda name=name, model=model: preflight.check_weights(
                name, model, work_dir, bool(pre.get("hash_weights", True))
            ),
        )
    preflight_ok = all(r["status"] != "fail" for r in run.results)

    servers = cfg.get("servers", [])
    golden_jobs = [
        (name, dtype)
        for name, model in cfg["models"].items()
        for dtype in model.get("golden", {}).get("dtypes", [])
    ]
    if not preflight_ok:
        for spec in servers:
            run.skip(f"server.{spec['name']}", "preflight 失敗")
        for name, dtype in golden_jobs:
            run.skip(f"golden.{name}.{dtype}", "preflight 失敗")
    else:
        for spec in servers:
            run_server(run, cfg, spec, work_dir, report_dir)
        for name, dtype in golden_jobs:
            run_golden(run, cfg, cfg_path, name, dtype, work_dir, report_dir, no_resume)
    return assemble(True)
