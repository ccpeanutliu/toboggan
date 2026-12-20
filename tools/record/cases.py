"""相容性 fixture 的標準 request 組（計畫第 9 節）。

相容性的定義是從真實 vLLM 錄下來的行為，不是文件或記憶。所以這裡刻意包含
「不確定 vLLM 會怎麼回」的案例（不支援的欄位、tool_choice: required、頂層的 reasoning_effort），
全部照實錄下來，M3 再照 fixture 實作。

`expect` 用來判定狀態碼：ok 預期 2xx、error 預期 4xx、any 接受 2xx 或 4xx 以探索相容性。失敗案例也保留原始回應。
"""

from __future__ import annotations

from dataclasses import dataclass, field

SEED = 1234

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_local_time",
        "description": "Get the current local time for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


@dataclass(frozen=True)
class Case:
    id: str
    path: str
    body: dict | str | None = None  # str：原樣送出（測 JSON 格式錯誤）
    method: str = "POST"
    expect: str = "ok"
    note: str = ""
    stream: bool = field(default=False)


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def build_cases(model: str, profile: dict) -> list[Case]:
    """profile 來自設定檔的 [models.<name>.fixtures]。

    thinking_off：關閉 thinking 的 chat_template_kwargs。
    reasoning_efforts：放進 chat_template_kwargs 測的值。
    reasoning_efforts_toplevel：放在 request 頂層測的值。
    """
    off = dict(profile.get("thinking_off", {"enable_thinking": False}))
    efforts = list(profile.get("reasoning_efforts", []))
    efforts_top = list(profile.get("reasoning_efforts_toplevel", []))
    chat = "/v1/chat/completions"
    comp = "/v1/completions"

    def chat_body(messages, *, thinking_off=True, **extra) -> dict:
        body = {
            "model": model,
            "messages": messages,
            "seed": SEED,
            "temperature": 0,
            "max_tokens": 48,
        }
        if thinking_off:
            body["chat_template_kwargs"] = dict(off)
        return body | extra

    hello = _user("Say hello in one short sentence.")
    weather = _user("What's the weather in Taipei right now? Use the tool.")
    history = [
        {"role": "user", "content": "Pick a number between 1 and 10."},
        {
            "role": "assistant",
            "content": "I pick 7.",
            "reasoning_content": "The user wants a number. Seven is a fine choice.",
        },
        {"role": "user", "content": "Double it."},
    ]
    history_alt = [
        {k if k != "reasoning_content" else "reasoning": v for k, v in message.items()}
        for message in history
    ]
    tool_roundtrip = [
        weather[0],
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Taipei"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": '{"city": "Taipei", "temperature": 24, "unit": "celsius", "sky": "cloudy"}',
        },
    ]
    with_usage = {"stream": True, "stream_options": {"include_usage": True}}

    cases = [
        Case("get_health", "/health", method="GET"),
        Case("get_models", "/v1/models", method="GET"),
        Case(
            "get_version",
            "/version",
            method="GET",
            expect="any",
            note="vLLM 的版本，用來標記 fixture 來源",
        ),
        Case(
            "get_openapi",
            "/openapi.json",
            method="GET",
            expect="any",
            note="有的話就是完整的 request schema",
        ),
        # --- chat：基本與 streaming ---
        Case("chat_basic", chat, chat_body(hello)),
        Case("chat_stream", chat, chat_body(hello, stream=True), stream=True),
        Case("chat_stream_usage", chat, chat_body(hello, **with_usage), stream=True),
        Case(
            "chat_system_multiturn",
            chat,
            chat_body(
                [
                    {"role": "system", "content": "You are terse."},
                    {"role": "user", "content": "Pick a number between 1 and 10."},
                    {"role": "assistant", "content": "7."},
                    {"role": "user", "content": "Double it."},
                ]
            ),
        ),
        # --- 長度與停止條件 ---
        Case(
            "chat_max_tokens_1",
            chat,
            chat_body(hello, max_tokens=1),
            note="finish_reason 應為 length",
        ),
        Case(
            "chat_max_completion_tokens",
            chat,
            {
                k: v
                for k, v in chat_body(hello, max_completion_tokens=8).items()
                if k != "max_tokens"
            },
        ),
        Case(
            "chat_stop",
            chat,
            chat_body(_user("Count from 1 to 10, separated by commas."), stop=["5"]),
        ),
        Case(
            "chat_stop_stream",
            chat,
            chat_body(_user("Count from 1 to 10, separated by commas."), stop=["5"], **with_usage),
            stream=True,
        ),
        # --- 取樣參數 ---
        Case(
            "chat_sampling",
            chat,
            chat_body(
                hello,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.0,
                presence_penalty=1.5,
                repetition_penalty=1.0,
            ),
        ),
        Case(
            "chat_no_sampling_params",
            chat,
            {
                "model": model,
                "messages": hello,
                "max_tokens": 48,
                "chat_template_kwargs": dict(off),
            },
            note="不帶 temperature 與 seed，看預設值的行為",
        ),
        # --- thinking ---
        Case(
            "chat_thinking_default",
            chat,
            chat_body(_user("What is 17 * 23?"), thinking_off=False, max_tokens=512),
            note="不帶 chat_template_kwargs；看 reasoning 的欄位名稱",
        ),
        Case(
            "chat_thinking_default_stream",
            chat,
            chat_body(_user("What is 17 * 23?"), thinking_off=False, max_tokens=512, **with_usage),
            stream=True,
        ),
        Case(
            "chat_thinking_truncated",
            chat,
            chat_body(_user("What is 17 * 23?"), thinking_off=False, max_tokens=8),
            note="thinking 還沒結束就被截斷時 content 與 reasoning 各是什麼",
        ),
        Case("chat_thinking_off", chat, chat_body(_user("What is 17 * 23?"), max_tokens=64)),
        Case(
            "chat_preserve_thinking_true",
            chat,
            chat_body(
                history,
                thinking_off=False,
                max_tokens=256,
                chat_template_kwargs={"preserve_thinking": True},
            ),
            note="和 false 那筆比 usage.prompt_tokens，就知道歷史的 reasoning 有沒有進 prompt",
        ),
        Case(
            "chat_preserve_thinking_false",
            chat,
            chat_body(
                history,
                thinking_off=False,
                max_tokens=256,
                chat_template_kwargs={"preserve_thinking": False},
            ),
        ),
        Case(
            "chat_preserve_thinking_true_reasoning_field",
            chat,
            chat_body(
                history_alt,
                thinking_off=False,
                max_tokens=256,
                chat_template_kwargs={"preserve_thinking": True},
            ),
            expect="any",
            note="歷史訊息的 reasoning 改放在 `reasoning` 欄位；server 只認其中一個欄位名時，"
            "這筆和 reasoning_content 那筆的 prompt_tokens 會不同",
        ),
        # --- tools ---
        Case(
            "chat_tools_auto",
            chat,
            chat_body(weather, tools=[WEATHER_TOOL], tool_choice="auto", max_tokens=256),
        ),
        Case(
            "chat_tools_auto_stream",
            chat,
            chat_body(
                weather, tools=[WEATHER_TOOL], tool_choice="auto", max_tokens=256, **with_usage
            ),
            stream=True,
        ),
        Case(
            "chat_tools_default_choice",
            chat,
            chat_body(weather, tools=[WEATHER_TOOL], max_tokens=256),
            note="不帶 tool_choice",
        ),
        Case(
            "chat_tools_none",
            chat,
            chat_body(weather, tools=[WEATHER_TOOL], tool_choice="none", max_tokens=96),
        ),
        Case(
            "chat_tools_parallel",
            chat,
            chat_body(
                _user("What time is it in Osaka, and what's the weather there? Use the tools."),
                tools=[WEATHER_TOOL, TIME_TOOL],
                tool_choice="auto",
                max_tokens=256,
            ),
        ),
        Case(
            "chat_tools_roundtrip",
            chat,
            chat_body(tool_roundtrip, tools=[WEATHER_TOOL], tool_choice="auto", max_tokens=96),
        ),
        Case(
            "chat_tools_thinking",
            chat,
            chat_body(
                weather,
                thinking_off=False,
                tools=[WEATHER_TOOL],
                tool_choice="auto",
                max_tokens=512,
            ),
            note="reasoning 與 tool_calls 同時出現時的格式",
        ),
        Case(
            "chat_tools_required",
            chat,
            chat_body(weather, tools=[WEATHER_TOOL], tool_choice="required", max_tokens=256),
            expect="any",
            note="本引擎不做 guided decoding，這筆只記錄 vLLM 的行為",
        ),
        Case(
            "chat_tools_named",
            chat,
            chat_body(
                weather,
                tools=[WEATHER_TOOL],
                max_tokens=256,
                tool_choice={"type": "function", "function": {"name": "get_weather"}},
            ),
            expect="any",
            note="同上",
        ),
        # --- completions ---
        Case(
            "completions_basic",
            comp,
            {
                "model": model,
                "prompt": "The capital of France is",
                "max_tokens": 16,
                "temperature": 0,
                "seed": SEED,
            },
        ),
        Case(
            "completions_stream",
            comp,
            {
                "model": model,
                "prompt": "The capital of France is",
                "max_tokens": 16,
                "temperature": 0,
                "seed": SEED,
                **with_usage,
            },
            stream=True,
        ),
        Case(
            "completions_token_ids",
            comp,
            {
                "model": model,
                "prompt": [1000, 2000, 3000, 4000],
                "max_tokens": 8,
                "temperature": 0,
                "seed": SEED,
            },
            expect="any",
            note="bench 用 token id 陣列當 prompt，確認 server 接受",
        ),
        Case(
            "completions_ignore_eos",
            comp,
            {
                "model": model,
                "prompt": "Hello",
                "max_tokens": 8,
                "temperature": 0,
                "seed": SEED,
                "ignore_eos": True,
            },
            expect="any",
            note="bench 用的 vLLM 擴充欄位",
        ),
        # --- 錯誤 ---
        Case(
            "err_unknown_field",
            chat,
            chat_body(hello, definitely_not_a_field=1),
            expect="any",
            note="計畫要求不支援的欄位回 400；先看 vLLM 怎麼做",
        ),
        Case(
            "err_unknown_model", chat, chat_body(hello) | {"model": "no-such-model"}, expect="error"
        ),
        Case(
            "err_unknown_model_stream",
            chat,
            chat_body(hello, stream=True) | {"model": "no-such-model"},
            expect="error",
            stream=True,
            note="streaming 的錯誤是 JSON 還是 SSE",
        ),
        Case("err_missing_messages", chat, {"model": model}, expect="error"),
        Case("err_empty_messages", chat, chat_body([]), expect="error"),
        Case("err_bad_temperature", chat, chat_body(hello, temperature=-1), expect="error"),
        Case(
            "err_max_tokens_too_large",
            chat,
            chat_body(hello, max_tokens=100_000_000),
            expect="error",
        ),
        Case(
            "err_tool_choice_without_tools",
            chat,
            chat_body(hello, tool_choice="auto"),
            expect="any",
        ),
        Case("err_malformed_json", chat, '{"model": "x", "messages": [', expect="error"),
        Case("err_not_found", "/v1/no-such-endpoint", method="GET", expect="error"),
    ]
    for effort in efforts:
        cases.append(
            Case(
                f"chat_reasoning_effort_{effort}",
                chat,
                chat_body(
                    _user("What is 17 * 23?"),
                    thinking_off=False,
                    max_tokens=512,
                    chat_template_kwargs={"reasoning_effort": effort},
                ),
            )
        )
    for effort in efforts_top:
        cases.append(
            Case(
                f"chat_reasoning_effort_toplevel_{effort}",
                chat,
                chat_body(
                    _user("What is 17 * 23?"),
                    thinking_off=False,
                    max_tokens=512,
                    reasoning_effort=effort,
                ),
                expect="any",
                note="頂層的 reasoning_effort",
            )
        )
    assert len({c.id for c in cases}) == len(cases)
    return cases
