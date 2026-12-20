"""把一組標準 request 送到 server，錄下完整的 response 與 /metrics（M0）。

輸出目錄：
  <out>/<case_id>.json    request、狀態碼、header、body；streaming 另存原始 SSE 與逐筆事件
  <out>/metrics_before.txt、metrics_after.txt
  <out>/index.json        摘要、意外的狀態碼與驗收失敗原因
"""

from __future__ import annotations

import json
import time
from io import StringIO
from pathlib import Path

import httpx

from tools.common.sse import DONE, parse_data_line
from tools.common.version import read_version
from tools.record.cases import Case, build_cases

_KEEP_HEADERS = ("content-type", "transfer-encoding", "cache-control", "connection", "x-request-id")


def unexpected_status(expect: str, status: int | None) -> bool:
    if status is None:
        return True
    if expect == "ok":
        return not 200 <= status < 300
    if expect == "error":
        return not 400 <= status < 500
    return not (200 <= status < 300 or 400 <= status < 500)


def _reject_constant(value: str) -> None:
    # json.loads 預設也接受 JSON 規格以外的 NaN 和 Infinity。
    raise ValueError(value)


_FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}


def parse_stream(text: str) -> tuple[list, str | None]:
    """保留出錯後的所有事件。只有原始 data: [DONE] 能結束串流。"""
    events = []
    done = False
    terminated = False
    seen = set()
    finished = set()
    pending = False
    problem = None
    # SSE 只以 CR、LF 或 CRLF 分行。JSON 字串內的 U+2028 不是事件邊界。
    for raw in StringIO(text, newline=None):
        line = raw.removesuffix("\n")
        if not line:
            pending = False
            if done:
                terminated = True
            continue
        if line.startswith("event:") and line[6:].strip() == "error":
            problem = problem or "SSE error event"
        data = parse_data_line(line)
        if data is None:
            continue
        if done:
            problem = problem or "SSE data after [DONE]"
        if pending:
            problem = problem or "missing SSE event separator"
        pending = True
        if data == DONE:
            done = True
            events.append(DONE)
            continue
        try:
            event = json.loads(data, parse_constant=_reject_constant)
        except ValueError:
            event = {"_unparsed": data}
            problem = problem or "invalid SSE JSON"
        events.append(event)
        if not isinstance(event, dict):
            problem = problem or "expected SSE JSON object"
        elif "error" in event or event.get("type") == "error" or event.get("object") == "error":
            problem = problem or "SSE error chunk"
        elif "choices" in event:
            choices = event["choices"]
            if not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices):
                problem = problem or "invalid SSE choices"
                continue
            for choice in choices:
                if not isinstance(choice.get("delta"), dict) and not isinstance(
                    choice.get("text"), str
                ):
                    problem = problem or "missing SSE delta or text"
                index = choice.get("index", 0)
                if not isinstance(index, int) or index < 0:
                    problem = problem or "invalid SSE choice index"
                    continue
                seen.add(index)
                if index in finished:
                    problem = problem or "SSE choice after finish_reason"
                reason = choice.get("finish_reason")
                if reason is not None:
                    if not isinstance(reason, str) or reason not in _FINISH_REASONS:
                        problem = problem or "invalid SSE finish_reason"
                    finished.add(index)
        elif "usage" not in event:
            problem = problem or "missing SSE choices"
    if not done:
        problem = f"{problem}, missing [DONE]" if problem else "missing [DONE]"
    elif not terminated:
        problem = problem or "truncated SSE [DONE] event"
    elif len(events) == 1:
        problem = problem or "empty SSE stream"
    elif not finished or seen != finished:
        problem = problem or "missing SSE finish_reason"
    return events, problem


def check_body(path: str, body: object) -> str | None:
    if path == "/v1/models":
        models = body.get("data") if isinstance(body, dict) else None
        if not isinstance(models, list) or not models:
            return "invalid model list"
        for card in models:
            if not isinstance(card, dict) or not isinstance(card.get("id"), str) or not card["id"]:
                return "invalid model id"
            length = card.get("max_model_len")
            if length is not None and (not isinstance(length, int) or length <= 0):
                return "invalid max_model_len"
        return None
    if path not in ("/v1/completions", "/v1/chat/completions"):
        return None
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices or "error" in body:
        return "invalid completion response"
    for choice in choices:
        if not isinstance(choice, dict):
            return "invalid completion choice"
        reason = choice.get("finish_reason")
        if not isinstance(reason, str) or reason not in _FINISH_REASONS:
            return "invalid completion finish_reason"
        if path == "/v1/completions" and not isinstance(choice.get("text"), str):
            return "missing completion text"
        if path == "/v1/chat/completions" and not isinstance(choice.get("message"), dict):
            return "missing chat message"
    return None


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
    content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type == "text/event-stream":
        events, problem = parse_stream(text)
        record |= {"raw": text, "events": events}
    else:
        problem = "expected SSE response"
        try:
            record["body"] = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            record["body_text"] = text
    if response.is_success and case.expect == "ok":
        if case.stream and problem:
            record["stream_error"] = problem
        elif not case.stream and (error := check_body(case.path, record.get("body"))):
            record["response_error"] = error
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
    diagnostics = {}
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
            unexpected = unexpected_status(case.expect, status)
            if unexpected:
                diagnostics[case.id] = (
                    entry.get("error") or f"HTTP {status}, expected {case.expect}"
                )
            elif problem := entry["response"].get("stream_error") or entry["response"].get(
                "response_error"
            ):
                diagnostics[case.id] = problem
            (out_dir / f"{case.id}.json").write_text(
                json.dumps(entry, ensure_ascii=False, indent=1)
            )
            index.append(
                {
                    "id": case.id,
                    "status": status,
                    "expect": case.expect,
                    "unexpected": unexpected,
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
        "invalid": list(diagnostics),
        "diagnostics": diagnostics,
        "index": index,
    }
    (out_dir / "index.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary
