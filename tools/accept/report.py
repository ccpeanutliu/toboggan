"""把驗收結果寫成 report-<commit>-<gpu>-<開始時間>.json 與同名的 .md。

報告要小到能帶出隔離環境，而且一份就要能定位問題：每項失敗都附 log 尾段。
"""

from __future__ import annotations

import json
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


def bench_rows(report: dict) -> list[str]:
    rows = [
        "| 啟動組合 | workload | 並發 | 成功 / 總數 | 輸出 tok/s | TTFT p50 (ms) | TPOT p50 (ms) | 輸入 token 平均 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["results"]:
        if not (item["id"].startswith("server.") and item["id"].endswith(".bench")):
            continue
        name = item["id"][len("server.") : -len(".bench")]
        for level in item["detail"].get("levels", []):
            rows.append(
                f"| {name} | {level['workload']} | {level['concurrency']} | {level['ok']} / {level['requests']} "
                f"| {_num(level['output_tokens_per_s'])} | {_num((level['ttft_ms'] or {}).get('p50'))} "
                f"| {_num((level['tpot_ms'] or {}).get('p50'), 2)} | {_num(level['prompt_tokens_mean'], 0)} |"
            )
    return rows if len(rows) > 2 else []


def render_markdown(report: dict) -> str:
    v = report["version"]
    out = [
        f"# M0 驗收報告：{report['gpu_label']}",
        "",
        f"- 程式碼版本：`{v.get('commit')}`{'（dirty）' if v.get('dirty') else ''}，tree sha256 `{v.get('tree_sha256')}`",
        f"- 設定檔：`{report['config_file']}`（sha256 `{report['config_sha256'][:16]}…`）",
        f"- 時間：{report['started_at']} 到 {report['finished_at'] or '（沒有跑完）'}（UTC）",
        f"- 選取範圍：{report.get('selection') or '全部'}",
        f"- 結果：{report['summary']['pass']} 通過、{report['summary']['fail']} 失敗、{report['summary']['skip']} 略過",
        "",
    ]
    gpu = next(iter(_find(report, "preflight.gpu")), None)
    if gpu and gpu["detail"].get("gpus"):
        out += ["## GPU", ""]
        for g in gpu["detail"]["gpus"]:
            out.append(
                f"- GPU {g['index']}：{g['name']}，{g['memory_mib']} MiB，driver {g['driver']}，{g.get('arch', '架構未知')}"
            )
        out.append("")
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
    """檔名帶開始時間：同一個 commit 在同一種 GPU 上重跑一部分時，不會蓋掉完整那一輪的報告。"""
    stamp = report["started_at"].replace("-", "").replace(":", "").replace("+0000", "Z")
    return f"report-{short_commit(report['version'])}-{report['gpu_label']}-{stamp}"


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
