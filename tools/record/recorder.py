"""把一組標準 request 送到 server，錄下完整的 response 與 /metrics（M0）。

輸出目錄：
  <out>/<case_id>.json    request、狀態碼、header、body；streaming 另存原始 SSE 與逐筆事件
  <out>/metrics_before.txt、metrics_after.txt
  <out>/index.json        摘要與意外的狀態碼
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from tools.common.sse import DONE, iter_data
from tools.common.version import read_version
from tools.record.cases import Case, build_cases

_KEEP_HEADERS = ("content-type", "transfer-encoding", "cache-control", "connection", "x-request-id")


def _unexpected(case: Case, status: int | None) -> bool:
    if status is None:
        return True
    if case.expect == "ok":
        return not 200 <= status < 300
    if case.expect == "error":
        return not 400 <= status < 500
    return False


def _send(client: httpx.Client, base_url: str, case: Case) -> dict:
    url = base_url.rstrip("/") + case.path
    kwargs: dict = {}
    if isinstance(case.body, str):
        kwargs = {"content": case.body.encode(), "headers": {"content-type": "application/json"}}
    elif case.body is not None:
        kwargs = {"json": case.body}
    started = time.perf_counter()
    response = client.request(case.method, url, **kwargs)
    text = response.text
    record = {
        "status": response.status_code,
        "headers": {k: response.headers[k] for k in _KEEP_HEADERS if k in response.headers},
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        events = []
        for data in iter_data(iter(text.splitlines())):
            try:
                events.append(DONE if data == DONE else json.loads(data))
            except json.JSONDecodeError:
                events.append({"_unparsed": data})
        record |= {"raw": text, "events": events}
    else:
        try:
            record["body"] = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            record["body_text"] = text
    return record


def _message_content(out_dir: Path, case_id: str) -> str | None:
    path = out_dir / f"{case_id}.json"
    if not path.is_file():
        return None
    body = json.loads(path.read_text()).get("response", {}).get("body")
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def _sanity_warnings(out_dir: Path) -> list[str]:
    """錄完之後的基本檢查。fixture 照樣保留，這裡只是提醒哪些案例可能沒有錄到想看的東西。"""
    warnings = []
    # 大部分案例靠 profile 的 thinking_off 關掉 thinking。沒有真的關掉的話，max_tokens 很小的案例
    # 會全部截斷在 reasoning 裡，content 是空的，等於白錄。
    if not _message_content(out_dir, "chat_basic"):
        warnings.append(
            "chat_basic 的 content 是空的：thinking_off 的參數可能沒有真的關掉 thinking，"
            "其他 max_tokens 很小的案例也可能都截斷在 reasoning 裡"
        )
    return warnings


def record(
    base_url: str,
    model: str,
    profile: dict,
    out_dir: Path,
    timeout_s: float = 600.0,
    meta: dict | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases(model, profile)
    index = []
    # trust_env=False：打的是本機，不能被環境裡的 http_proxy 帶去走 proxy
    with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=30.0), trust_env=False) as client:

        def metrics(name: str) -> None:
            try:
                (out_dir / name).write_text(client.get(base_url.rstrip("/") + "/metrics").text)
            except httpx.HTTPError as exc:
                (out_dir / name).write_text(f"# 無法取得 /metrics：{type(exc).__name__}: {exc}\n")

        metrics("metrics_before.txt")
        for case in cases:
            entry = {
                "id": case.id,
                "expect": case.expect,
                "note": case.note,
                "stream": case.stream,
                "request": {"method": case.method, "path": case.path, "body": case.body},
            }
            try:
                entry["response"] = _send(client, base_url, case)
                status = entry["response"]["status"]
            except httpx.HTTPError as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                status = None
            (out_dir / f"{case.id}.json").write_text(
                json.dumps(entry, ensure_ascii=False, indent=1)
            )
            index.append(
                {
                    "id": case.id,
                    "status": status,
                    "expect": case.expect,
                    "unexpected": _unexpected(case, status),
                    "error": entry.get("error"),
                }
            )
        metrics("metrics_after.txt")
    summary = {
        "schema": 2,
        "warnings": _sanity_warnings(out_dir),
        "base_url": base_url,
        "model": model,
        "profile": profile,
        "meta": meta or {},
        "version": read_version(),
        "cases": len(index),
        "unexpected": [i["id"] for i in index if i["unexpected"]],
        "index": index,
    }
    (out_dir / "index.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary
