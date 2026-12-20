"""把驗收結果寫成 report-<commit>-<gpu>-<開始時間>-<run_id>.json 與同名的 .md。

報告要小到能帶出隔離環境，而且一份就要能定位問題：每項失敗都附 log 尾段。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from tools.common.version import short_commit

_MARK = {"pass": "通過", "fail": "失敗", "skip": "略過"}


def _find(report: dict, prefix: str) -> list[dict]:
    return [r for r in report["results"] if r["id"].startswith(prefix)]


def _num(value, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def server_rows(report: dict) -> list[str]:
    rows = [
        "| 啟動組合 | 模型 | 結果 | 秒數 | 錯誤訊息（log 最後幾行） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["results"]:
        if not (item["id"].startswith("server.") and item["id"].endswith(".start")):
            continue
        d = item["detail"]
        name = item["id"][len("server.") : -len(".start")]
        errors = "<br>".join(line.replace("|", "\\|") for line in d.get("error_lines", [])[-3:])
        state = d.get("state", item["status"])
        if state == "exited":
            state = f"exited（returncode {d.get('returncode')}）"
        rows.append(
            f"| {name} | {d.get('model', '')} | {state} | {d.get('seconds', '')} | {errors} |"
        )
    return rows if len(rows) > 2 else []


def _measurement(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _valid_level(level: dict) -> bool:
    if not isinstance(level, dict):
        return False
    if level.get("warmup_errors"):
        return False
    for key in ("ttft_ms", "tpot_ms", "first_text_ms"):
        dist = level.get(key)
        if dist is not None and (not isinstance(dist, dict) or not _measurement(dist.get("p50"))):
            return False
    ok = level.get("ok")
    rate = level.get("output_tokens_per_s")
    return (
        isinstance(ok, int)
        and ok > 0
        and ok == level.get("requests")
        and level.get("failed") == 0
        and _measurement(rate)
        and rate > 0
        and isinstance(level.get("workload"), str)
        and bool(level["workload"])
        and _measurement(level.get("prompt_tokens_mean"))
        and isinstance(level.get("concurrency"), int)
        and level["concurrency"] > 0
        and {"ttft_ms", "tpot_ms"} <= level.keys()
    )


def bench_succeeded(detail: dict) -> bool:
    """每個並發級別都要有 request，且全部成功，才可採用這組數字。"""
    levels = detail.get("levels")
    if (
        not isinstance(levels, list)
        or not levels
        or detail.get("server_died")
        or detail.get("partial")
    ):
        return False
    return all(_valid_level(level) for level in levels)


def bench_rows(report: dict) -> list[str]:
    if report.get("partial") or not report.get("finished_at"):
        return []
    rows = [
        "| 啟動組合 | workload | 並發 | 成功 / 總數 | 輸出 tok/s | 首個 choice p50 (ms) | 首段文字 p50 (ms) / 筆數 | TPOT 估計 p50 (ms) / 筆數 | 輸入 token 平均 | bench 版本 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["results"]:
        if not (item["id"].startswith("server.") and item["id"].endswith(".bench")):
            continue
        if item["status"] != "pass" or not bench_succeeded(item["detail"]):
            continue
        name = item["id"][len("server.") : -len(".bench")]
        version = item["detail"].get("schema", 1)
        for level in item["detail"]["levels"]:
            # 舊報告無法追溯完整串流，不能套用新版的樣本條件。
            timing = level if version == 2 else {}
            rows.append(
                f"| {name} | {level['workload']} | {level['concurrency']} | {level['ok']} / {level['requests']} "
                f"| {_num(level['output_tokens_per_s'])} | {_num((timing.get('ttft_ms') or {}).get('p50'))} "
                f"| {_num((timing.get('first_text_ms') or {}).get('p50'))} / {timing.get('first_text_samples', '—')} "
                f"| {_num((timing.get('tpot_ms') or {}).get('p50'), 2)} / {timing.get('tpot_samples', '—')} "
                f"| {_num(level['prompt_tokens_mean'], 0)} | {'舊版，未驗證串流' if version == 1 else version} |"
            )
    return rows if len(rows) > 2 else []


def gpu_rows(report: dict) -> list[str]:
    gpu = next(iter(_find(report, "preflight.gpu")), None)
    if not gpu:
        return []
    detail = gpu["detail"]
    rows = [f"- preflight.gpu {_MARK[gpu['status']]}"]
    if detail.get("error"):
        rows.append(f"- {detail['error']}")
    for g in detail.get("gpus", []):
        arch = f"，{g['arch']}" if g.get("arch") else ""
        rows.append(
            f"- GPU {g['index']} {g['name']}，{g['memory_mib']} MiB，driver {g['driver']}{arch}"
        )
    for device in detail.get("cuda_devices", []):
        status = "已驗證" if device["compute_verified"] else "未驗證"
        rows.append(f"- {device['device']} {device.get('arch', '')}，CUDA 運算{status}")
    return rows


def selection_text(report: dict) -> str:
    selection = report.get("selection") or {}
    scope = []
    if selection.get("only"):
        scope.append(f"`--only` 只跑 {selection['only']}")
    if selection.get("skip"):
        scope.append(f"`--skip` 略過 {selection['skip']}")
    if not scope:
        scope.append("全部")
    if selection.get("no_resume"):
        scope.append("`--no-resume` 重新產生 golden")
    return "，".join(scope)


def render_markdown(report: dict) -> str:
    v = report["version"]
    out = [
        f"# M0 驗收報告：{report['gpu_label']}",
        "",
        f"- run_id：`{report.get('run_id') or '未記錄'}`",
        f"- 程式碼版本：`{v.get('commit')}`{'（dirty）' if v.get('dirty') else ''}，tree sha256 `{v.get('tree_sha256')}`",
        f"- 設定檔：`{report['config_file']}`（sha256 `{report['config_sha256'][:16]}…`）",
        f"- 時間：{report['started_at']} 到 {report['finished_at'] or '（沒有跑完）'}（UTC）",
        f"- 選取範圍：{selection_text(report)}",
        f"- 結果：{report['summary']['pass']} 通過、{report['summary']['fail']} 失敗、{report['summary']['skip']} 略過",
        "",
    ]
    if rows := gpu_rows(report):
        out += ["## GPU", "", *rows, ""]
    imports = next(iter(_find(report, "preflight.imports")), None)
    if imports:
        versions = "、".join(f"{k} {v}" for k, v in imports["detail"].get("versions", {}).items())
        out += [f"套件：{versions}", ""]

    out += ["## 各項結果", "", "| 項目 | 結果 | 秒數 |", "| --- | --- | --- |"]
    out += [f"| `{r['id']}` | {_MARK[r['status']]} | {r['seconds']} |" for r in report["results"]]
    out.append("")

    if rows := server_rows(report):
        out += ["## vLLM 啟動結果", "", *rows, ""]
    if rows := bench_rows(report):
        out += ["## Baseline", "", *rows, ""]

    fixtures = [
        r for r in report["results"] if r["id"].endswith(".fixtures") and r["status"] != "skip"
    ]
    if fixtures:
        out += ["## Fixture 錄製", ""]
        for item in fixtures:
            d = item["detail"]
            out.append(
                f"- `{item['id']}`：{d.get('cases')} 筆，封存檔 `{d.get('archive')}`"
                f"（{d.get('archive_bytes')} bytes）。狀態碼與預期不同的案例：{d.get('unexpected') or '無'}"
            )
            for case, problem in d.get("diagnostics", {}).items():
                out.append(f"  - `{case}` {problem}")
            for warning in d.get("warnings") or []:
                out.append(f"  - 注意：{warning}")
        out.append("")

    golden = [
        r for r in report["results"] if r["id"].startswith("golden.") and r["status"] != "skip"
    ]
    if golden:
        out += ["## Golden", ""]
        for item in golden:
            d = item["detail"]
            out.append(f"### `{item['id']}`：{_MARK[item['status']]}")
            out.append("")
            if "prompts_ok" in d:
                out.append(
                    f"- {d['prompts_ok']} 個 prompt 成功、{d['prompts_failed']} 個失敗，{d.get('seconds')} 秒"
                )
                out.append(
                    f"- 模型類別 `{d.get('model_class')}`，裝置 {d.get('devices')}，kernel 路徑 {d.get('kernels')}"
                )
                out.append(
                    f"- checkpoint 裡沒有被用到的 key 數：{(d.get('loading') or {}).get('unexpected_keys')}"
                )
                long_tokens = {k: v for k, v in d.get("n_tokens", {}).items() if "long" in k}
                out.append(f"- 長 prompt 的 token 數：{long_tokens}")
                resumed = d.get("prompts_resumed") or []
                out.append(
                    f"- 沿用之前結果的 prompt：{len(resumed)} 個{' ' + str(resumed) if resumed else ''}"
                )
                mismatch = d.get("teacher_forced_mismatch") or {}
                out.append(f"- greedy 與整段 forward 不一致的 prompt：{mismatch or '無'}")
            for problem in d.get("problems", []):
                out.append(f"- 問題：{problem}")
            out.append("")

    failures = [r for r in report["results"] if r["status"] == "fail"]
    if failures:
        out += ["## 失敗項目的細節", ""]
        for item in failures:
            d = item["detail"]
            out += [f"### `{item['id']}`", ""]
            brief = {
                k: v
                for k, v in d.items()
                if k
                not in (
                    "log_tail",
                    "traceback",
                    "levels",
                    "status_by_case",
                    "n_tokens",
                    "generated",
                    "min_margin",
                )
            }
            out += ["```json", json.dumps(brief, ensure_ascii=False, indent=1)[:6000], "```", ""]
            for key in ("traceback", "log_tail"):
                if d.get(key):
                    out += [f"{key}：", "", "```", d[key][-6000:], "```", ""]
    return "\n".join(out) + "\n"


def report_stem(report: dict) -> str:
    """同一輪的進度與最終報告共用檔名，舊報告沿用原本的時間戳。"""
    stamp = report["started_at"].replace("-", "").replace(":", "").replace("+0000", "Z")
    suffix = f"-{report['run_id']}" if report.get("run_id") else ""
    return f"report-{short_commit(report['version'])}-{report['gpu_label']}-{stamp}{suffix}"


def write_json(report: dict, report_dir: Path) -> Path:
    """寫 JSON。先寫暫存檔再改名，執行途中反覆呼叫也不會留下寫到一半的檔案。"""
    path = report_dir / f"{report_stem(report)}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    tmp.replace(path)
    return path


def write_report(report: dict, report_dir: Path) -> tuple[Path, Path]:
    json_path = write_json(report, report_dir)
    md_path = json_path.with_suffix(".md")
    md_path.write_text(render_markdown(report))
    return json_path, md_path
