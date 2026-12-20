"""API conformance：把 M0 從真實 vLLM 錄下的 fixture 拿來對本引擎重播，比對 schema 與欄位（計畫第 8、9 節）。

做法：
- 每筆 fixture 的 request 原樣送進本引擎的 FastAPI app。
- 模型輸出不比（每 PR 在 CPU 上跑，沒有真實權重）：用「重播 engine」照 fixture 裡 vLLM 的輸出還原出模型原文
  （reasoning、`</think>`、content、qwen3_coder 的 tool call 標記），逐 token 吐給 API 層。
  所以 detokenize、stop 字串、reasoning 與 tool parser、response 組裝都是本引擎自己做的，結果應該和 vLLM 相同。
- 比對：HTTP status；JSON 的 key 與型別（遞迴）；一組要求值也相同的欄位（finish_reason、reasoning、content、
  tool call 的 name 與 arguments、error 的 type/param/code…）；串流的 chunk 種類順序與每種 chunk 的 schema；
  /metrics 的必要名稱。id、created、token 數等每次不同或和 tokenizer 有關的值只比型別。
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from engine.core.sequence import Sequence
from engine.server.async_engine import RequestTimes, StepUpdate
from tools.record.recorder import check_body, parse_stream, unexpected_status

FIXTURE_ROOT = Path(__file__).parent / "fixtures"

# 計畫刻意和 vLLM 不同的案例：status 或內容不同是預期的（理由寫在 M3 devlog）
DEVIATIONS = {
    "err_unknown_field": "計畫第 9 節：不支援的欄位回 400；vLLM 靜默忽略",
    "chat_tools_required": "計畫第 11 節：tool_choice 只支援 auto 與 none，required 由 gateway 送 vLLM",
    "chat_tools_named": "同上：指定函式的 tool_choice 不支援",
    "get_version": "/version 是 vLLM 專屬，不在計畫的 endpoint 清單",
    "get_openapi": "不提供 OpenAPI schema",
}

# 值也要相同的欄位（路徑最後一段）。其他欄位只比型別。
VALUE_KEYS = {"object", "finish_reason", "stop_reason", "role", "type", "param", "code", "owned_by",
              "include_usage", "max_model_len", "root"}  # fmt: skip
# 不比的欄位：值每次不同、或取決於 tokenizer 與部署
IGNORE_KEYS = {"id", "created", "system_fingerprint", "elapsed_s"}

REQUIRED_METRICS = [
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:time_to_first_token_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:prompt_tokens",
    "vllm:generation_tokens",
    "vllm:kv_cache_usage_perc",
]


# ---- 載入 ----


@dataclass
class FixtureSet:
    dir: Path
    model: str
    cases: dict[str, dict]
    metrics_after: str | None


def _check_entry(index: Path, item: dict, case: dict, *, allow_invalid: bool) -> None:
    request = case.get("request") if isinstance(case, dict) else None
    response = case.get("response") if isinstance(case, dict) else None
    if not (
        isinstance(request, dict)
        and isinstance(request.get("method"), str)
        and request["method"]
        and isinstance(request.get("path"), str)
        and request["path"].startswith("/")
        and isinstance(response, dict)
        and isinstance(response.get("status"), int)
        and response["status"] == item.get("status")
        and response["status"] // 100 in (2, 4)
        and case.get("id") == item["id"]
        and case.get("expect") in ("ok", "any", "error")
        and case["expect"] == item.get("expect")
    ):
        raise ValueError(f"{index} 的 {item['id']} 缺少有效的 request、response 或與索引不符")

    if allow_invalid:
        return
    problem = None
    if unexpected_status(case["expect"], response["status"]):
        problem = f"HTTP {response['status']}, expected {case['expect']}"
    elif case["expect"] == "ok":
        if case.get("stream") or "events" in response:
            events, problem = parse_stream(response.get("raw") or "")
            if events != response.get("events"):
                problem = problem or "SSE 事件與原始記錄不符"
        else:
            problem = check_body(request["path"], response.get("body"))
    if problem:
        raise ValueError(f"{index} 的 {item['id']} 無效，{problem}")


def fixture_sets(root: Path = FIXTURE_ROOT, *, allow_invalid: bool = False) -> list[FixtureSet]:
    out = []
    for index in sorted(root.glob("**/index.json")):
        summary = json.loads(index.read_text())
        cases = {}
        for item in summary.get("index", []):
            path = index.parent / f"{item['id']}.json"
            if path.exists():
                case = json.loads(path.read_text())
                _check_entry(index, item, case, allow_invalid=allow_invalid)
                cases[item["id"]] = case
        if not cases or len(cases) != len(summary["index"]) or len(cases) != summary.get("cases"):
            raise ValueError(f"{index} 錄製資料不完整")
        invalid = summary.get("invalid") or summary.get("unexpected")
        if invalid and not allow_invalid:
            raise ValueError(f"{index} 含無效案例 {invalid}，請勿採用診斷用封存檔")
        metrics = index.parent / "metrics_after.txt"
        out.append(
            FixtureSet(
                index.parent,
                summary.get("model", ""),
                cases,
                metrics.read_text() if metrics.exists() else None,
            )
        )
    return out


# ---- 由 vLLM 的輸出還原模型原文 ----


@dataclass
class Script:
    text: str  # 模型原文
    engine_reason: str  # engine 結束的原因（stop 會在結尾加 eos）
    reasoning: bool  # 輸出是不是從 reasoning 開始


def _tool_markup(calls: list[dict]) -> str:
    out = ""
    for c in calls:
        fn = c.get("function", {})
        args = json.loads(fn.get("arguments") or "{}")
        out += f"<tool_call>\n<function={fn.get('name', '')}>\n"
        for k, v in args.items():
            out += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
        out += "</function>\n</tool_call>"
    return out


def _from_message(reasoning, content, calls, finish, stop_reason) -> Script:
    text = ""
    if reasoning is not None:
        text += reasoning
        if content is not None or calls or finish != "length":
            text += "</think>"
    if content is not None:
        text += content
    if calls:
        text += ("\n\n" if content else "") + _tool_markup(calls)
    reason = "length" if finish == "length" else "stop"
    if isinstance(stop_reason, str):
        text += stop_reason
        reason = "length"  # stop 字串由本引擎自己偵測；重播 engine 不送 eos
    return Script(text, reason, reasoning is not None)


def script_for(case: dict) -> Script | None:
    resp = case.get("response") or {}
    req = case.get("request") or {}
    if resp.get("status") != 200 or req.get("method") != "POST":
        return None
    if "events" in resp:
        chunks = [e for e in resp["events"] if isinstance(e, dict) and e.get("choices")]
        if not chunks:
            return None
        if "text" in chunks[0]["choices"][0]:  # completions
            text = "".join(c["choices"][0].get("text") or "" for c in chunks)
            last = chunks[-1]["choices"][0]
            return _from_message(None, text, [], last.get("finish_reason"), last.get("stop_reason"))
        reasoning = content = None
        calls: dict[int, dict] = {}
        finish = stop_reason = None
        for c in chunks:
            ch = c["choices"][0]
            d = ch.get("delta") or {}
            if d.get("reasoning"):
                reasoning = (reasoning or "") + d["reasoning"]
            if d.get("content"):
                content = (content or "") + d["content"]
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(
                    tc.get("index", 0), {"function": {"name": "", "arguments": ""}}
                )
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                finish, stop_reason = ch["finish_reason"], ch.get("stop_reason")
        return _from_message(
            reasoning, content, [calls[k] for k in sorted(calls)], finish, stop_reason
        )
    body = resp.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    if "text" in choice:
        return _from_message(
            None, choice["text"], [], choice.get("finish_reason"), choice.get("stop_reason")
        )
    m = choice.get("message") or {}
    return _from_message(m.get("reasoning"), m.get("content"), m.get("tool_calls") or [], choice.get("finish_reason"), choice.get("stop_reason"))  # fmt: skip


class _ReplayStream:
    def __init__(self, prompt_ids, tokens, reason):
        self.seq = Sequence(prompt_ids, None)
        self.times = RequestTimes()
        self.tokens, self.reason = tokens, reason

    def abort(self):
        pass

    async def __aiter__(self):
        n = len(self.tokens)
        for i, t in enumerate(self.tokens):
            await asyncio.sleep(0)
            last = i == n - 1
            yield StepUpdate(
                [t], last, self.reason if last else None, len(self.seq.prompt_ids), i + 1
            )


class ReplayEngine:
    """照稿輸出的 engine：submit 時吐出目前 case 的 token。沒有稿（不該產生輸出的 case）時輸出一個 eos。"""

    healthy = True

    def __init__(self, tok):
        self.tok = tok
        # 重播已解碼的模型輸出時不能再做 NFC，否則會改掉原文的 Unicode 碼位。
        # 只調整重播專用的副本，保留 server 處理輸入的 tokenizer 設定。
        self.output_encoder = copy.deepcopy(tok.hf.backend_tokenizer)
        self.output_encoder.normalizer = None
        self.script: Script | None = None

    def start(self, loop=None):
        pass

    def stop(self):
        pass

    def stats(self):
        from engine.server.metrics import EngineStats

        return EngineStats(0, 0, 0.0, 0.0, 0)

    def submit(self, prompt_ids, params):
        s = self.script
        eos = self.tok.eos_token_id
        if s is None:
            return _ReplayStream(prompt_ids, [eos], "stop")
        tokens = self.output_encoder.encode(s.text, add_special_tokens=False).ids
        if s.engine_reason == "stop":
            tokens.append(eos)
        if not tokens:
            tokens = [eos]
        return _ReplayStream(prompt_ids, tokens, s.engine_reason)


# ---- 比對 ----


@dataclass
class Report:
    case: str
    problems: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.problems.append(msg)


def _kind(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    return "object"


def compare_json(expected, actual, rep: Report, path: str = "$") -> None:
    key = path.rsplit(".", 1)[-1].split("[")[0]
    if key in IGNORE_KEYS:
        return
    ke, ka = _kind(expected), _kind(actual)
    if ke != ka:
        rep.add(f"{path}：型別 vLLM={ke}、本引擎={ka}（{_short(expected)} / {_short(actual)}）")
        return
    if ke == "object":
        for k in expected.keys() - actual.keys():
            rep.add(f"{path}.{k}：本引擎少了這個欄位")
        for k in actual.keys() - expected.keys():
            rep.add(f"{path}.{k}：本引擎多了這個欄位")
        for k in expected.keys() & actual.keys():
            compare_json(expected[k], actual[k], rep, f"{path}.{k}")
    elif ke == "array":
        if len(expected) != len(actual):
            rep.add(f"{path}：長度 vLLM={len(expected)}、本引擎={len(actual)}")
        for i, (a, b) in enumerate(zip(expected, actual, strict=False)):
            compare_json(a, b, rep, f"{path}[{i}]")
    elif key in VALUE_KEYS and expected != actual:
        rep.add(f"{path}：值 vLLM={_short(expected)}、本引擎={_short(actual)}")


def _short(v) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= 80 else s[:77] + "..."


def compare_message(expected: dict, actual: dict, rep: Report, path: str) -> None:
    """chat message 的內容（reasoning、content、tool call）要和 vLLM 相同。"""
    for k in ("reasoning", "content"):
        if expected.get(k) != actual.get(k):
            rep.add(
                f"{path}.{k}：值 vLLM={_short(expected.get(k))}、本引擎={_short(actual.get(k))}"
            )
    ec, ac = expected.get("tool_calls") or [], actual.get("tool_calls") or []
    for i, (a, b) in enumerate(zip(ec, ac, strict=False)):
        fa, fb = a.get("function", {}), b.get("function", {})
        if fa.get("name") != fb.get("name"):
            rep.add(
                f"{path}.tool_calls[{i}].function.name：vLLM={fa.get('name')}、本引擎={fb.get('name')}"
            )
        if json.loads(fa.get("arguments") or "{}") != json.loads(fb.get("arguments") or "{}"):
            rep.add(
                f"{path}.tool_calls[{i}].function.arguments：vLLM={fa.get('arguments')}、本引擎={fb.get('arguments')}"
            )
        if not str(b.get("id", "")).startswith("chatcmpl-tool-"):
            rep.add(f"{path}.tool_calls[{i}].id：格式不是 chatcmpl-tool-*")


def _event_kind(e) -> str:
    if e == "[DONE]":
        return "done"
    if "error" in e:
        return "error"
    choices = e.get("choices")
    if choices == [] or (choices is None and "usage" in e):
        return "usage"
    ch = choices[0]
    if ch.get("finish_reason") is not None:
        return "finish"
    if "role" in (ch.get("delta") or {}):
        return "role"
    return "delta"


def _collapse(kinds: list[str]) -> list[str]:
    out = []
    for k in kinds:
        if not out or out[-1] != k or k != "delta":
            out.append(k)
    return out


def _merged_message(events) -> dict:
    """把串流的 delta 拼回一個 message（tool call 以帶 id 的 delta 開始，之後的 arguments 接上去）。"""
    reasoning = content = None
    calls: list[dict] = []
    for e in events:
        if not isinstance(e, dict) or not e.get("choices"):
            continue
        d = e["choices"][0].get("delta") or {}
        if d.get("reasoning"):
            reasoning = (reasoning or "") + d["reasoning"]
        if d.get("content"):
            content = (content or "") + d["content"]
        for tc in d.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if tc.get("id"):
                calls.append(
                    {"id": tc["id"], "function": {"name": fn.get("name"), "arguments": ""}}
                )
            if calls and fn.get("arguments"):
                calls[-1]["function"]["arguments"] += fn["arguments"]
    return {"reasoning": reasoning, "content": content, "tool_calls": calls}


def compare_stream(expected: list, actual: list, rep: Report) -> None:
    ke = _collapse([_event_kind(e) for e in expected])
    ka = _collapse([_event_kind(e) for e in actual])
    if ke != ka:
        rep.add(f"串流 chunk 順序：vLLM={ke}、本引擎={ka}")
    firsts_e = {}
    for e in expected:
        firsts_e.setdefault(_event_kind(e), e)
    firsts_a = {}
    for e in actual:
        firsts_a.setdefault(_event_kind(e), e)
    for kind in firsts_e.keys() & firsts_a.keys():
        if kind == "done":
            continue
        e, a = firsts_e[kind], firsts_a[kind]
        if kind in ("delta", "finish"):  # delta 的內容由 token 與 parser 決定切法，只比外層
            e = {**e, "choices": [{**e["choices"][0], "delta": {}}]}
            a = {**a, "choices": [{**a["choices"][0], "delta": {}}]}
        compare_json(e, a, rep, f"<{kind} chunk>")
    em, am = _merged_message(expected), _merged_message(actual)
    if (
        em["content"] is not None and em["tool_calls"]
    ):  # 有 tool call 時開頭空白的切法不同（見 parser.py）
        em["content"], am["content"] = (
            em["content"].strip() or None,
            (am["content"] or "").strip() or None,
        )
    compare_message(em, am, rep, "<串流合併>")


def metric_names(text: str) -> set[str]:
    """metric family 名稱。counter 的 `_total` 字尾去掉（有沒有帶看 prometheus_client 的版本）。"""
    return {re.sub(r"_total$", "", n) for n in re.findall(r"^# TYPE (\S+) ", text or "", re.M)}


def compare_metrics(expected_text: str | None, actual_text: str, rep: Report) -> list[str]:
    """必要的 metric 本引擎一定要有；vLLM 有、本引擎沒有的其他 metric 回傳出來列在報告裡。"""
    ours = metric_names(actual_text)
    for name in REQUIRED_METRICS:
        if name not in ours:
            rep.add(f"/metrics 少了 {name}")
    theirs = metric_names(expected_text) if expected_text else set()
    return sorted(n for n in theirs - ours if n.startswith("vllm:"))


# ---- 重播 ----


def _compare_sse(expected: dict, text: str, rep: Report) -> None:
    events, problem = parse_stream(text)
    if expected["status"] >= 400:
        # 錯誤事件可能沒有正常生成的 finish_reason 與 DONE，直接比對事件內容。
        compare_json(expected["events"], events, rep)
    elif problem:
        rep.add(f"重播的 SSE 無效，{problem}")
    else:
        compare_stream(expected["events"], events, rep)


def replay(
    fs: FixtureSet, tok, model_root: str = "/models/replay"
) -> tuple[list[Report], list[str]]:
    """把一組 fixture 重播一遍，回傳每個 case 的報告與 vLLM 有、本引擎沒有的 metrics。"""
    from fastapi.testclient import TestClient

    import engine.server.app as appmod
    from engine.server.app import Server, ServerConfig, build_app

    models = (fs.cases.get("get_models") or {}).get("response", {}).get("body") or {}
    card = (models.get("data") or [{}])[0]
    config = ServerConfig(
        served_names=[fs.model],
        model_root=card.get("root", model_root),
        max_model_len=int(card.get("max_model_len") or 32768),
        reasoning_parser="qwen3",
        tool_parser="qwen3_coder",
        fingerprint="llm-engine-replay",
    )
    engine = ReplayEngine(tok)
    server = Server(config, engine, tok)
    start = [False]
    original = appmod.prompt_starts_in_reasoning
    appmod.prompt_starts_in_reasoning = lambda _ids, _special: start[0]
    reports = []
    try:
        with TestClient(build_app(server)) as client:
            for cid, case in fs.cases.items():
                rep = Report(cid)
                reports.append(rep)
                if "response" not in case:
                    continue
                req, exp = case["request"], case["response"]
                engine.script = script_for(case)
                start[0] = bool(engine.script and engine.script.reasoning)
                body = req.get("body")
                kwargs = {}
                if isinstance(body, str):
                    kwargs = {
                        "content": body.encode(),
                        "headers": {"content-type": "application/json"},
                    }
                elif body is not None:
                    kwargs = {"json": body}
                r = client.request(req["method"], req["path"], **kwargs)
                if cid in DEVIATIONS:
                    continue
                if r.status_code != exp["status"]:
                    rep.add(
                        f"status：vLLM={exp['status']}、本引擎={r.status_code}（{r.text[:120]}）"
                    )
                    continue
                if "events" in exp:
                    _compare_sse(exp, r.text, rep)
                elif "body" in exp:
                    try:
                        ours = r.json()
                    except ValueError:
                        rep.add(f"body：vLLM 是 JSON，本引擎不是（{r.text[:80]}）")
                        continue
                    compare_json(exp["body"], ours, rep)
                    msg = (
                        ((exp["body"].get("choices") or [{}])[0] or {}).get("message")
                        if isinstance(exp["body"], dict)
                        else None
                    )
                    if msg is not None:
                        compare_message(
                            msg, ours["choices"][0]["message"], rep, "$.choices[0].message"
                        )
                elif exp.get("body_text", "") != r.text:
                    rep.add(f"body：vLLM={_short(exp.get('body_text'))}、本引擎={_short(r.text)}")
            metrics_rep = Report("/metrics")
            reports.append(metrics_rep)
            missing = compare_metrics(fs.metrics_after, client.get("/metrics").text, metrics_rep)
    finally:
        appmod.prompt_starts_in_reasoning = original
    return reports, missing
