"""tools/bench/stream.py：/v1/completions 單一 choice 串流的逐行驗證。"""

from __future__ import annotations

import json

import httpx
import pytest

from tools.bench.stream import CompletionStream


def event(obj) -> list[str]:
    """一個 SSE 事件在 aiter_lines() 裡的樣子：data 行加一個空行。"""
    data = obj if isinstance(obj, str) else json.dumps(obj)
    return [f"data: {data}", ""]


def chunk(text="x", finish=None, usage=None, **choice) -> list[str]:
    body = {
        "id": "cmpl-1",
        "object": "text_completion",
        "choices": [{"index": 0, "text": text, "finish_reason": finish, **choice}],
    }
    if usage is not None:
        body["usage"] = usage
    return event(body)


def usage_event(prompt=4, completion=3, **extra) -> list[str]:
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, **extra}
    return event({"id": "cmpl-1", "object": "text_completion", "choices": [], "usage": usage})


DONE = event("[DONE]")


def run(lines: list[str]) -> tuple[list[str | None], tuple[int, int]]:
    stream = CompletionStream()
    outputs = [stream.feed(line) for line in lines]
    return outputs, stream.finish()


def valid() -> list[str]:
    return chunk("a") + chunk("") + chunk("b", "length") + usage_event(4, 3) + DONE


# ---- 合法串流 ----


def test_separate_usage_event():
    outputs, tokens = run(valid())
    assert [o for o in outputs if o is not None] == ["a", "", "b"]
    assert tokens == (4, 3)


def test_feed_returns_text_on_data_line_and_none_otherwise():
    stream = CompletionStream()
    data, blank = chunk("hi")
    assert stream.feed(data) == "hi"  # 立刻回傳，不等事件結尾的空行
    assert stream.feed(blank) is None
    final_data, final_blank = chunk("", "stop")
    assert stream.feed(final_data) == ""  # 空文字仍是 choice，回傳空字串而不是 None
    assert stream.feed(final_blank) is None
    for line in usage_event(2, 2) + DONE:
        assert stream.feed(line) is None
    assert stream.finish() == (2, 2)


def test_usage_on_final_choice_with_continuous_stats():
    lines = (
        chunk("a", usage={"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        + chunk("b", "stop", usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})
        + DONE
    )
    assert run(lines)[1] == (4, 2)


def test_final_choice_usage_followed_by_usage_event():
    # vLLM 開 continuous_usage_stats 加 include_usage 時兩者都會送
    usage = {"prompt_tokens": 4, "completion_tokens": 2}
    lines = chunk("a") + chunk("b", "stop", usage=usage) + usage_event(4, 2) + DONE
    assert run(lines)[1] == (4, 2)


def test_empty_text_and_multi_token_chunks_are_valid():
    # MTP：兩個 chunk 帶 9 個 token；隨機輸入：兩個 chunk 的文字都是空字串
    lines = chunk("") + chunk("", "length") + usage_event(16, 9) + DONE
    outputs, tokens = run(lines)
    assert [o for o in outputs if o is not None] == ["", ""]
    assert tokens == (16, 9)


def test_single_finishing_chunk():
    assert run(chunk("", "length") + usage_event(1, 1) + DONE)[1] == (1, 1)


def test_comments_extra_blank_lines_and_engine_fields_are_ignored():
    lines = (
        [": keep-alive", ""]
        + chunk("a", logprobs=None, stop_reason=None, token_ids=None)
        + chunk("b", "stop", stop_reason=None)
        + usage_event(4, 2)
        + DONE
        + [""]
    )
    assert run(lines)[1] == (4, 2)


def test_data_without_space_after_colon():
    lines = ['data:{"choices":[{"text":"a","finish_reason":"stop"}]}', ""]
    lines += usage_event(1, 1) + ["data:[DONE]", ""]
    assert run(lines)[1] == (1, 1)


def test_httpx_line_splitting_keeps_event_separators():
    body = "".join(line + "\n" for line in valid())
    lines = list(httpx.Response(200, content=body.encode()).iter_lines())
    assert run(lines)[1] == (4, 3)


def test_crlf_framing_through_httpx():
    body = "".join(line + "\r\n" for line in valid())
    lines = list(httpx.Response(200, content=body.encode()).iter_lines())
    assert run(lines)[1] == (4, 3)


# ---- 不合格的串流 ----

USAGE = {"prompt_tokens": 4, "completion_tokens": 1}

INVALID = {
    # [DONE] 與分隔
    "missing done": (chunk("a", "stop") + usage_event(4, 1), r"\[DONE\] 結束"),
    "truncated done": (chunk("a", "stop") + usage_event(4, 1) + ["data: [DONE]"], "截斷"),
    "repeated done": (valid() + DONE, r"重複收到 \[DONE\]"),
    "data after done": (valid() + chunk("z"), r"\[DONE\] 之後還有資料"),
    "missing separator": (
        [chunk("a")[0], chunk("b", "stop")[0], ""] + usage_event(4, 2) + DONE,
        "沒有以空行結束",
    ),
    # SSE 會把同一事件的多行 data 接起來；這裡每行都必須自成完整 JSON，所以直接拒絕
    "multi-line data event": (["data: {", 'data: "choices": []}', ""] + DONE, "不是合法 JSON"),
    "done without separator before": (
        [chunk("a", "stop")[0]] + usage_event(4, 1) + DONE,
        "沒有以空行結束",
    ),
    "unknown field": (["id: 1", ""] + valid(), "無法辨識的 SSE 行"),
    "other event type": (["event: ping"] + valid(), "不支援的 SSE 事件類型"),
    # 錯誤事件與 JSON
    "sse error event": (chunk("a") + ["event: error", 'data: {"x": 1}', ""], "SSE error"),
    "error chunk": (
        chunk("a") + event({"error": {"message": "boom", "code": 500}}) + DONE,
        "錯誤事件",
    ),
    "error object": (event({"object": "error", "message": "boom"}) + DONE, "錯誤事件"),
    "error type": (event({"type": "error", "message": "boom"}) + DONE, "錯誤事件"),
    "invalid json": (event("{not json") + DONE, "不是合法 JSON"),
    "nan": (
        event('{"choices": [], "usage": {"prompt_tokens": NaN, "completion_tokens": 1}}') + DONE,
        "不是合法 JSON",
    ),
    "non-object": (event("[1, 2]") + DONE, "JSON 物件"),
    "missing choices": (event({"id": "x"}) + DONE, "缺少 choices"),
    "choices not list": (event({"choices": {"text": "a"}}) + DONE, "必須是陣列"),
    # choice
    "two choices": (
        event({"choices": [{"index": 0, "text": "a"}, {"index": 1, "text": "b"}]}) + DONE,
        "單一 choice",
    ),
    "choice not object": (event({"choices": ["a"]}) + DONE, "choice 必須是 JSON 物件"),
    "choice index 1": (chunk("a", "stop", index=1) + usage_event(4, 1) + DONE, "index"),
    "choice index bool": (chunk("a", "stop", index=False) + usage_event(4, 1) + DONE, "index"),
    "missing text": (event({"choices": [{"index": 0}]}) + DONE, "缺少字串 text"),
    "null text": (chunk(None, "stop") + usage_event(4, 1) + DONE, "缺少字串 text"),
    "choice after finish": (
        chunk("a", "stop") + chunk("b") + usage_event(4, 2) + DONE,
        "finish_reason 之後還有 choice",
    ),
    "second finish": (
        chunk("a", "stop") + chunk("", "stop") + usage_event(4, 1) + DONE,
        "finish_reason 之後還有 choice",
    ),
    "finish error": (chunk("a", "error") + usage_event(4, 1) + DONE, "finish_reason 異常"),
    "finish abort": (chunk("a", "abort") + usage_event(4, 1) + DONE, "finish_reason 異常"),
    "finish empty string": (chunk("a", "") + usage_event(4, 1) + DONE, "finish_reason 異常"),
    "finish not string": (chunk("a", 1) + usage_event(4, 1) + DONE, "finish_reason 異常"),
    "finish unhashable": (chunk("a", ["stop"]) + usage_event(4, 1) + DONE, "finish_reason 異常"),
    "missing finish": (chunk("a") + DONE, "沒有 finish_reason"),
    "missing output": (DONE, "沒有任何輸出"),
    # usage 的位置
    "missing usage": (chunk("a", "stop") + DONE, "最終 usage"),
    "usage only on earlier chunk": (
        chunk("a", usage=USAGE) + chunk("b", "stop") + DONE,
        "最終 usage",
    ),
    "usage event before finish": (
        chunk("a") + usage_event(4, 1) + chunk("b", "stop") + DONE,
        "finish_reason 之前",
    ),
    "repeated usage event": (
        chunk("a", "stop") + usage_event(4, 1) + usage_event(4, 1) + DONE,
        "重複收到獨立的 usage",
    ),
    "empty choices without usage": (
        chunk("a", "stop") + event({"choices": []}) + DONE,
        "沒有 usage",
    ),
    "empty choices with null usage": (
        chunk("a", "stop") + event({"choices": [], "usage": None}) + DONE,
        "沒有 usage",
    ),
    # usage 的內容
    "usage not object": (
        chunk("a", "stop") + event({"choices": [], "usage": [4, 1]}) + DONE,
        "usage 必須是 JSON 物件",
    ),
    "zero completion": (chunk("a", "stop") + usage_event(4, 0) + DONE, "completion_tokens"),
    "negative completion": (chunk("a", "stop") + usage_event(4, -1) + DONE, "completion_tokens"),
    "bool completion": (chunk("a", "stop") + usage_event(4, True) + DONE, "completion_tokens"),
    "float completion": (chunk("a", "stop") + usage_event(4, 1.0) + DONE, "completion_tokens"),
    "string completion": (chunk("a", "stop") + usage_event(4, "1") + DONE, "completion_tokens"),
    "null completion": (chunk("a", "stop") + usage_event(4, None) + DONE, "completion_tokens"),
    "missing completion": (
        chunk("a", "stop") + event({"choices": [], "usage": {"prompt_tokens": 4}}) + DONE,
        "completion_tokens",
    ),
    "zero completion on final choice": (
        chunk("a", "stop", usage={"prompt_tokens": 4, "completion_tokens": 0}) + DONE,
        "completion_tokens",
    ),
    "missing prompt": (
        chunk("a", "stop") + event({"choices": [], "usage": {"completion_tokens": 1}}) + DONE,
        "prompt_tokens",
    ),
    "zero prompt": (chunk("a", "stop") + usage_event(0, 1) + DONE, "prompt_tokens"),
    "bool prompt": (chunk("a", "stop") + usage_event(True, 1) + DONE, "prompt_tokens"),
    "total mismatch": (
        chunk("a", "stop") + usage_event(4, 1, total_tokens=9) + DONE,
        "total_tokens",
    ),
    "prompt changes": (
        chunk("a", "stop", usage=USAGE) + usage_event(5, 1) + DONE,
        "prompt_tokens 前後不一致",
    ),
    "completion decreases": (
        chunk("a", "stop", usage={"prompt_tokens": 4, "completion_tokens": 3})
        + usage_event(4, 2)
        + DONE,
        "completion_tokens 變少",
    ),
}


@pytest.mark.parametrize(("lines", "message"), list(INVALID.values()), ids=list(INVALID))
def test_invalid_streams_raise(lines, message):
    with pytest.raises(ValueError, match=message):
        run(lines)


def test_feed_after_finish_raises():
    stream = CompletionStream()
    for line in valid():
        stream.feed(line)
    stream.finish()
    with pytest.raises(ValueError, match="已經結束"):
        stream.feed("")
    with pytest.raises(ValueError, match="只能呼叫一次"):
        stream.finish()


def test_error_message_is_truncated():
    huge = "x" * 10_000
    stream = CompletionStream()
    with pytest.raises(ValueError) as info:
        stream.feed(f"data: {{bad {huge}")
    assert len(str(info.value)) < 400


def test_nullable_error_is_not_an_error_event():
    payload = {"choices": [{"text": "x", "finish_reason": "stop"}], "error": None}
    assert run(event(payload) + usage_event(1, 1) + DONE)[1] == (1, 1)
    with pytest.raises(ValueError, match="錯誤事件"):
        run(event(payload | {"error": {}}) + usage_event(1, 1) + DONE)
