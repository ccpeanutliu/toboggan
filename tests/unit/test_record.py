from __future__ import annotations

import json

from tools.record.cases import build_cases
from tools.record.recorder import record

PROFILE = {
    "thinking_off": {"enable_thinking": False},
    "reasoning_efforts": ["low", "xhigh"],
    "reasoning_efforts_toplevel": ["none"],
}


def test_cases_cover_the_compat_contract():
    cases = build_cases("m", PROFILE)
    ids = {c.id for c in cases}
    assert {
        "chat_reasoning_effort_low",
        "chat_reasoning_effort_xhigh",
        "chat_reasoning_effort_toplevel_none",
    } <= ids
    bodies = [c.body for c in cases if isinstance(c.body, dict)]
    fields = set().union(*(b.keys() for b in bodies))
    # 計畫第 9 節列出的 request 欄位都要出現在至少一個案例裡
    required = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "stream_options",
        "stop",
        "seed",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "chat_template_kwargs",
    }
    assert required <= fields
    kwargs = set().union(
        *(b["chat_template_kwargs"].keys() for b in bodies if "chat_template_kwargs" in b)
    )
    assert {"enable_thinking", "reasoning_effort", "preserve_thinking"} <= kwargs
    paths = {c.path for c in cases}
    assert {"/v1/chat/completions", "/v1/completions", "/v1/models", "/health"} <= paths
    # max_completion_tokens 那筆不能同時帶 max_tokens
    case = next(c for c in cases if c.id == "chat_max_completion_tokens")
    assert "max_tokens" not in case.body and case.body["max_completion_tokens"] == 8
    # 關閉 thinking 的參數來自 profile
    qwen4 = build_cases("m", {"thinking_off": {"reasoning_effort": "off"}})
    basic = next(c for c in qwen4 if c.id == "chat_basic")
    assert basic.body["chat_template_kwargs"] == {"reasoning_effort": "off"}


def test_record_against_fake_server(fake_server, tmp_path):
    url = fake_server()
    summary = record(url, "fake-model", PROFILE, tmp_path / "fx")
    cases = build_cases("fake-model", PROFILE)
    assert summary["cases"] == len(cases)
    for case in cases:
        assert (tmp_path / "fx" / f"{case.id}.json").is_file()
    assert (tmp_path / "fx" / "metrics_before.txt").read_text().startswith("# TYPE")
    assert "fake:requests_total" in (tmp_path / "fx" / "metrics_after.txt").read_text()

    stream = json.loads((tmp_path / "fx" / "chat_stream_usage.json").read_text())["response"]
    assert stream["status"] == 200 and stream["raw"].startswith("data: ")
    assert stream["events"][-1] == "[DONE]"
    assert stream["events"][-2]["usage"]["completion_tokens"] == 48
    assert stream["headers"]["content-type"].startswith("text/event-stream")

    basic = json.loads((tmp_path / "fx" / "chat_basic.json").read_text())
    assert basic["request"]["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert basic["response"]["body"]["choices"][0]["message"]["role"] == "assistant"

    malformed = json.loads((tmp_path / "fx" / "err_malformed_json.json").read_text())
    assert malformed["response"]["status"] == 400

    by_id = {i["id"]: i for i in summary["index"]}
    assert (
        by_id["err_unknown_model"]["status"] == 404 and not by_id["err_unknown_model"]["unexpected"]
    )
    # 假 server 沒有 /openapi.json；expect=any 的案例不算意外
    assert by_id["get_openapi"]["status"] == 404 and not by_id["get_openapi"]["unexpected"]
    # 假 server 對 temperature=-1 回 400、對過大的 max_tokens 回 400：預期是 4xx，不算意外
    assert (
        not by_id["err_bad_temperature"]["unexpected"]
        and by_id["err_bad_temperature"]["status"] == 400
    )
    # 預期 2xx 的案例如果回了別的狀態碼，要被標出來
    unexpected = set(summary["unexpected"])
    assert unexpected == {i["id"] for i in summary["index"] if i["unexpected"]}
    assert all(by_id[i]["expect"] != "any" for i in unexpected)
    assert "chat_basic" not in unexpected
    # 歷史訊息的 reasoning 欄位：兩種欄位名各錄一筆
    alt = json.loads(
        (tmp_path / "fx" / "chat_preserve_thinking_true_reasoning_field.json").read_text()
    )
    assistant = alt["request"]["body"]["messages"][1]
    assert "reasoning" in assistant and "reasoning_content" not in assistant
    original = json.loads((tmp_path / "fx" / "chat_preserve_thinking_true.json").read_text())
    assert "reasoning_content" in original["request"]["body"]["messages"][1]
    assert summary["warnings"] == []  # chat_basic 有內容


def test_record_survives_a_dead_server(tmp_path):
    summary = record("http://127.0.0.1:9", "m", PROFILE, tmp_path / "fx", timeout_s=2.0)
    assert all(i["status"] is None and i["unexpected"] for i in summary["index"])
    assert "無法取得" in (tmp_path / "fx" / "metrics_before.txt").read_text()
    assert any("chat_basic" in w for w in summary["warnings"])


def test_record_cli_rejects_invalid_capture(tmp_path, monkeypatch):
    from tools.record import __main__ as cli

    cfg = tmp_path / "m0.toml"
    cfg.write_text(
        '[run]\ngpu_label="cpu"\nwork_dir="."\n[models.tiny]\npath="."\nserved_name="test"\n'
    )
    monkeypatch.setattr(
        cli, "record", lambda *args: {"cases": 1, "unexpected": [], "invalid": ["chat_stream"]}
    )
    assert (
        cli.main(
            [
                "--config",
                str(cfg),
                "--model",
                "tiny",
                "--base-url",
                "https://audit.invalid",
                "--out",
                str(tmp_path),
            ]
        )
        == 1
    )


def test_corrupt_responses_cannot_become_reference_data(tmp_path, monkeypatch):
    from functools import partial

    import httpx

    from tools.record import recorder
    from tools.record.cases import Case

    cases = [
        Case("explore", "/probe", expect="any"),
        Case("broken", "/v1/chat/completions"),
        Case("empty", "/v1/completions"),
        Case("no_finish", "/stream", stream=True),
        Case("finish_error", "/error", stream=True),
    ]

    def reply(request):
        path = request.url.path
        if path == "/probe":
            return httpx.Response(500)
        if path == "/v1/chat/completions":
            return httpx.Response(200, text="<html>gateway error</html>")
        if path == "/v1/completions":
            return httpx.Response(200, json={"choices": []})
        choice = {"text": "abc", "finish_reason": "error" if path == "/error" else None}
        data = json.dumps({"choices": [choice]})
        return httpx.Response(
            200,
            text=f"data: {data}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(recorder, "build_cases", lambda *_: cases)
    monkeypatch.setattr(
        httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(reply))
    )
    result = record("https://mock.invalid", "tiny", {}, tmp_path)
    assert result["invalid"] == [case.id for case in cases]
