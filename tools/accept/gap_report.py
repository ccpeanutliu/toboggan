"""把帶出來的 report-*.json 彙整成 docs/gap-report.md（M0 的驗收文件）。

python -m tools.accept.gap_report reports/report-*.json -o docs/gap-report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.accept.report import bench_rows, gpu_rows, selection_text, server_rows


def _failure_reason(detail: dict) -> str:
    if detail.get("server_died"):
        return "server process 提前結束"
    if error := detail.get("error") or detail.get("diagnostics") or detail.get("problems"):
        return str(error)[:300]
    weights = [
        f"{key}={detail[key]}"
        for key in ("mismatched", "missing_on_disk", "not_in_expected_list")
        if detail.get(key)
    ]
    if weights:
        return ", ".join(weights)[:300]
    if "status" in detail:
        return f"HTTP {detail['status']} {detail.get('body', '')}"[:300]
    for level in detail.get("levels") or []:
        if isinstance(level, dict) and level.get("warmup_errors"):
            return f"暖身失敗，{level['warmup_errors'][0]}"[:300]
        if isinstance(level, dict) and level.get("errors"):
            return str(level["errors"][0])[:300]
    if "levels" in detail:
        return "量測缺漏或未全部成功"
    return str(detail.get("errors") or detail.get("state") or "詳見該輪驗收報告")[:300]


def render(reports: list[dict]) -> str:
    out = [
        "# Gap report：vLLM 在各 GPU 上的實際狀況",
        "",
        "這份文件由 `python -m tools.accept.gap_report` 從 `reports/` 的報告產生，不要手改。",
        "數字與結論都來自下列報告；沒有對應報告的 GPU 一律視為未驗證。",
        "",
        "| GPU | run_id | 報告的程式碼版本 | 時間（UTC） | 通過 / 失敗 / 略過 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        v, s = r["version"], r["summary"]
        dirty = "（dirty）" if v.get("dirty") else ""
        out.append(
            f"| {r['gpu_label']} | `{r.get('run_id') or '未記錄'}` | `{str(v.get('commit'))[:12]}`{dirty} | {r['finished_at'] or '沒有跑完'} "
            f"| {s['pass']} / {s['fail']} / {s['skip']} |"
        )
    out.append("")
    for r in reports:
        out += [f"## {r['gpu_label']}（{r['started_at']}）", ""]
        if run_id := r.get("run_id"):
            out.append(f"- run_id：`{run_id}`")
        out.append(f"- 選取範圍：{selection_text(r)}")
        out.extend(gpu_rows(r))
        for item in r["results"]:
            if item["status"] == "fail" and item["id"] != "preflight.gpu":
                reason = _failure_reason(item["detail"]).replace("\n", " ")
                out.append(f"- `{item['id']}` 失敗，{reason}")
        out.append("")
        if rows := server_rows(r):
            out += ["### 哪些組合跑得起來", "", *rows, ""]
        else:
            out += ["這份報告沒有 vLLM 啟動結果。", ""]
        if rows := bench_rows(r):
            out += ["### Baseline 數字", "", *rows, ""]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.accept.gap_report")
    parser.add_argument("reports", nargs="+")
    parser.add_argument("-o", "--out")
    args = parser.parse_args(argv)
    reports = sorted(
        (json.loads(Path(p).read_text()) for p in args.reports),
        key=lambda r: (r["gpu_label"], r["started_at"]),
    )
    text = render(reports)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
