"""conformance harness 自己的測試：用 M0 的錄製工具對本引擎（tiny 模型）錄 fixture，再重播比對。

自己對自己應該全部通過；改掉 fixture 裡的欄位名、finish_reason、tool call 之後要抓得到。
"""

from __future__ import annotations

import json
import threading
import time

import pytest
import uvicorn

from engine.frontend.tokenizer import Tokenizer
from engine.server.app import build_app
from tests.conformance.harness import ReplayEngine, Script, fixture_sets, replay
from tests.server.conftest import make_server
from tools.record.recorder import record

MODEL = "Qwen/Qwen3.8-27B"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory, tiny_model, tiny_tok, tiny_qwen3_8):
    # 固定測試 server 的亂數來源，chat_no_sampling_params 仍不傳 seed。
    server = make_server(
        tiny_model,
        tiny_tok,
        tiny_qwen3_8,
        max_model_len=2048,
        served_names=[MODEL],
        engine_seed=0,
        reasoning_parser="qwen3",
        tool_parser="qwen3_coder",
    )
    uv = uvicorn.Server(
        uvicorn.Config(build_app(server), host="127.0.0.1", port=0, log_level="warning")
    )
    t = threading.Thread(target=uv.run, daemon=True)
    t.start()
    while not uv.started:
        time.sleep(0.05)
    port = uv.servers[0].sockets[0].getsockname()[1]
    out = tmp_path_factory.mktemp("fixtures") / "self"
    profile = {
        "thinking_off": {"enable_thinking": False},
        "reasoning_efforts": [],
        "reasoning_efforts_toplevel": [],
    }
    try:
        record(f"http://127.0.0.1:{port}", MODEL, profile, out)
    finally:
        uv.should_exit = True
        t.join(10)
    return out.parent


def run(root, tok):
    # 自錄測試刻意包含超出 tiny 詞表的 request，需比對失敗內容。
    [fs] = fixture_sets(root, allow_invalid=True)
    reports, _ = replay(fs, tok)
    return {r.case: r.problems for r in reports}


def test_self_recorded_fixtures_pass(recorded, tiny_qwen3_8):
    problems = {k: v for k, v in run(recorded, Tokenizer(tiny_qwen3_8)).items() if v}
    # 錄的時候 token id 超出 tiny 的詞表所以 400；重播 engine 不檢查詞表（真實 fixture 的 id 屬於真實模型）
    assert problems.pop("completions_token_ids", ["status：vLLM=400"])[0].startswith(
        "status：vLLM=400"
    )
    assert not problems, json.dumps(problems, ensure_ascii=False, indent=1)


def _edit(root, case_id, fn, dest):
    import shutil

    shutil.copytree(root, dest)
    path = dest / "self" / f"{case_id}.json"
    data = json.loads(path.read_text())
    fn(data)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return dest


def test_renamed_reasoning_field_is_caught(recorded, tmp_path, tiny_qwen3_8):
    def rename(d):
        m = d["response"]["body"]["choices"][0]["message"]
        m["reasoning_content"] = m.pop("reasoning")

    root = _edit(recorded, "chat_thinking_default", rename, tmp_path / "a")
    probs = run(root, Tokenizer(tiny_qwen3_8))["chat_thinking_default"]
    assert any("reasoning_content：本引擎少了" in p for p in probs) and any(
        ".reasoning：本引擎多了" in p for p in probs
    )


def test_tool_calls_are_rebuilt_and_compared(recorded, tmp_path, tiny_qwen3_8):
    call = {"id": "chatcmpl-tool-0123456789abcdef", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Taipei", "unit": "celsius"}'}}  # fmt: skip

    def as_tool_call(d):
        ch = d["response"]["body"]["choices"][0]
        ch["message"].update(content=None, tool_calls=[call])
        ch["finish_reason"] = "tool_calls"
        ch["stop_reason"] = None

    good = _edit(recorded, "chat_tools_auto", as_tool_call, tmp_path / "good")
    assert run(good, Tokenizer(tiny_qwen3_8))["chat_tools_auto"] == []

    def wrong(d):
        as_tool_call(d)
        d["response"]["body"]["choices"][0]["finish_reason"] = "stop"

    bad = _edit(recorded, "chat_tools_auto", wrong, tmp_path / "bad")
    probs = run(bad, Tokenizer(tiny_qwen3_8))["chat_tools_auto"]
    assert any("finish_reason" in p for p in probs)


def test_stream_shape_change_is_caught(recorded, tmp_path, tiny_qwen3_8):
    def drop_role_chunk(d):
        d["response"]["events"] = d["response"]["events"][1:]

    root = _edit(recorded, "chat_stream", drop_role_chunk, tmp_path / "s")
    probs = run(root, Tokenizer(tiny_qwen3_8))["chat_stream"]
    assert any("chunk 順序" in p for p in probs)


@pytest.mark.parametrize("issue", ["invalid", "unexpected", "missing", "empty"])
def test_bad_recording_is_not_a_reference(tmp_path, issue):
    item = {"id": "chat", "status": 200, "expect": "ok"}
    summary = {"cases": 1, "index": [item], "invalid": [], "unexpected": []}
    if issue == "empty":
        summary.update(cases=0, index=[])
    elif issue != "missing":
        case = {
            "id": "chat",
            "expect": "ok",
            "request": {"method": "GET", "path": "/health"},
            "response": {"status": 200},
        }
        (tmp_path / "chat.json").write_text(json.dumps(case))
        summary[issue] = ["chat"]
    (tmp_path / "index.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="index.json"):
        fixture_sets(tmp_path)


@pytest.mark.parametrize(
    "issue",
    [
        "empty_case",
        "request",
        "response",
        "status",
        "wrong_expectation",
        "broken_models",
        "missing_done",
        "id",
        "valid",
    ],
)
def test_import_checks_each_case_against_its_index(tmp_path, issue):
    item = {"id": "health", "status": 200, "expect": "ok"}
    case = {
        "id": "health",
        "expect": "ok",
        "request": {"method": "GET", "path": "/health"},
        "response": {"status": 200},
    }
    if issue == "empty_case":
        case.clear()
    elif issue in ("request", "response", "id"):
        del case[issue]
    elif issue == "status":
        case["response"]["status"] = 500
    elif issue == "wrong_expectation":
        item["status"] = case["response"]["status"] = 404
    elif issue == "broken_models":
        case["request"]["path"] = "/v1/models"
        case["response"]["body"] = {"data": [None]}
    elif issue == "missing_done":
        case["stream"] = True
        event = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        case["response"].update(raw=f"data: {json.dumps(event)}\n\n", events=[event])
    (tmp_path / "index.json").write_text(json.dumps({"cases": 1, "index": [item]}))
    (tmp_path / "health.json").write_text(json.dumps(case))
    if issue == "valid":
        assert fixture_sets(tmp_path)[0].cases == {"health": case}
    else:
        with pytest.raises(ValueError, match="health"):
            fixture_sets(tmp_path)


def test_replay_preserves_decomposed_unicode(tiny_qwen3_8):
    tok = Tokenizer(tiny_qwen3_8)
    text = "u\u030a"
    before = tok.encode(text)
    engine = ReplayEngine(tok)
    assert tok.encode(text) == before
    engine.script = Script(text, "length", False)
    stream = engine.submit([1], None)
    assert tok.decode(stream.tokens) == text


def test_replay_stream_does_not_split_unicode_line_separators():
    from tests.conformance.harness import Report, _compare_sse

    event = {"choices": [{"delta": {"content": "a\u2028b"}, "finish_reason": "stop"}]}
    text = "data: " + json.dumps(event, ensure_ascii=False) + "\n\ndata: [DONE]\n\n"
    rep = Report("unicode")
    _compare_sse({"status": 200, "events": [event, "[DONE]"]}, text, rep)
    assert not rep.problems


def test_replay_reports_bad_stream_and_can_compare_expected_sse_error():
    from tests.conformance.harness import Report, _compare_sse

    event = {"error": {"code": 404}}
    text = f"data: {json.dumps(event)}\n\n"
    failed = Report("chat_stream")
    _compare_sse({"status": 200, "events": []}, text, failed)
    assert failed.problems and "SSE" in failed.problems[0]
    rejected = Report("err_unknown_model_stream")
    _compare_sse({"status": 404, "events": [event]}, text, rejected)
    assert not rejected.problems
    _compare_sse({"status": 404, "events": [event]}, "", rejected)
    assert rejected.problems
