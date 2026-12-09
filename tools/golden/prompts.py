"""Golden 用的 20 個固定 prompt（M0）。

這份清單一旦產生過真實權重的 golden 就不要再改：改了等於所有 golden 作廢。
要加新的案例就加在最後面，並重跑 golden。

`thinking` 是抽象的模式名稱，實際傳給 chat template 的參數由設定檔的
`[models.<name>.golden.thinking]` 決定，因為兩個模型的參數不同：
Qwen3.8 用 enable_thinking 與 reasoning_effort（xhigh / medium / low），
Qwen4 用 reasoning_effort（xhigh / high / low / off）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    id: str
    kind: str  # "raw"：直接 tokenize；"chat"：套 chat template
    text: str | None = None
    messages: tuple[dict, ...] | None = None
    tools: tuple[dict, ...] | None = None
    thinking: str = "default"  # default / off / low
    note: str = ""


def _records(n: int) -> str:
    """決定性的長文：n 筆倉儲紀錄。不用亂數，內容只由 n 決定。

    每筆約 107 個字元。換算成 token 數是估計（每 token 3.3 到 4.5 個字元，150 筆約 3,500 到 4,900
    token），沒有用真實 tokenizer 驗證；實際長度以 manifest 記錄的為準，accept 會檢查有沒有超過 2,048。
    """
    goods = (
        "copper wire",
        "ceramic tiles",
        "glass vials",
        "steel bolts",
        "cotton bales",
        "rubber seals",
        "paper reels",
        "olive oil",
        "solar cells",
        "oak planks",
    )
    cities = ("Taipei", "Osaka", "Rotterdam", "Valparaiso", "Mombasa", "Gdansk", "Halifax")
    lines = []
    for i in range(n):
        a = (i * 7919 + 104729) % 9973
        b = (i * 31337 + 17) % 787
        lines.append(
            f"Record {i:04d}: warehouse {a % 97:02d} in {cities[i % len(cities)]} holds {b} crates of "
            f"{goods[(i * 3) % len(goods)]}, checked on day {a % 365 + 1}, batch code {a:04d}-{b:03d}."
        )
    return "\n".join(lines)


_WEATHER_TOOL = {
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

_TIME_TOOL = {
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

# 長 prompt 的長度刻意超過 Qwen4 QSA 的 indexer_budget（2,048 token），才會觸發 block 選擇
# （計畫第 12 節）。accept 會檢查 manifest 裡的實際 token 數。
LONG_PROMPT_IDS = ("chat_long_doc", "raw_long")
QSA_BUDGET_TOKENS = 2048

PROMPTS: tuple[Prompt, ...] = (
    Prompt("raw_short_en", "raw", text="The capital of France is"),
    Prompt("raw_one_word", "raw", text="Hello", note="極短輸入"),
    Prompt(
        "raw_code",
        "raw",
        text='def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n',
    ),
    Prompt("raw_zh", "raw", text="台灣最高的山是玉山，海拔"),
    Prompt(
        "raw_mixed",
        "raw",
        text="Order #4521 → 3× café au lait @ €2.50, total = €7.50\t(paid ✔) 🚀\n\n日付: 2026-12-09",
        note="數字、符號、emoji、空白混合",
    ),
    Prompt(
        "raw_repeat",
        "raw",
        text=" ".join(f"item{i % 7}" for i in range(331)),
        note="重複樣式，長度刻意不是 64 的倍數（GDN chunk size 是 64）",
    ),
    Prompt(
        "chat_hello",
        "chat",
        messages=({"role": "user", "content": "Hello! Who are you?"},),
    ),
    Prompt(
        "chat_hello_nothink",
        "chat",
        messages=({"role": "user", "content": "Hello! Who are you?"},),
        thinking="off",
    ),
    Prompt(
        "chat_system",
        "chat",
        messages=(
            {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
            {"role": "user", "content": "Why is the sky blue?"},
        ),
        thinking="off",
    ),
    Prompt(
        "chat_multiturn",
        "chat",
        messages=(
            {"role": "user", "content": "Pick a number between 1 and 10."},
            {"role": "assistant", "content": "I pick 7."},
            {"role": "user", "content": "Now multiply it by 6 and tell me the result."},
        ),
        thinking="off",
    ),
    Prompt(
        "chat_zh",
        "chat",
        messages=({"role": "user", "content": "請用三句話介紹台北 101。"},),
        thinking="off",
    ),
    Prompt(
        "chat_code",
        "chat",
        messages=(
            {
                "role": "user",
                "content": "Write a Python function that checks whether a string is a palindrome.",
            },
        ),
        thinking="off",
    ),
    Prompt(
        "chat_math_low",
        "chat",
        messages=({"role": "user", "content": "What is 17 * 23? Show your work briefly."},),
        thinking="low",
    ),
    Prompt(
        "chat_math_think",
        "chat",
        messages=(
            {
                "role": "user",
                "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip?",
            },
        ),
    ),
    Prompt(
        "chat_tool_weather",
        "chat",
        messages=({"role": "user", "content": "What's the weather in Taipei right now?"},),
        tools=(_WEATHER_TOOL,),
        thinking="off",
    ),
    Prompt(
        "chat_tool_two",
        "chat",
        messages=(
            {"role": "user", "content": "What time is it in Osaka, and what's the weather there?"},
        ),
        tools=(_WEATHER_TOOL, _TIME_TOOL),
        thinking="off",
    ),
    Prompt(
        "chat_tool_result",
        "chat",
        messages=(
            {"role": "user", "content": "What's the weather in Taipei right now?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Taipei"}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "content": '{"city": "Taipei", "temperature": 24, "unit": "celsius", "sky": "cloudy"}',
            },
        ),
        tools=(_WEATHER_TOOL,),
        thinking="off",
    ),
    Prompt(
        "chat_json",
        "chat",
        messages=(
            {
                "role": "user",
                "content": 'Return a JSON object with keys "name" and "year" for the first moon landing.',
            },
        ),
        thinking="off",
    ),
    Prompt(
        "chat_long_doc",
        "chat",
        messages=(
            {
                "role": "user",
                "content": _records(150)
                + "\n\nWhich city does record 0042 belong to, and what goods does it hold?",
            },
        ),
        thinking="off",
        note="長 context，超過 2,048 token",
    ),
    Prompt("raw_long", "raw", text=_records(260), note="更長的 context，raw 路徑"),
)

assert len(PROMPTS) == 20
assert len({p.id for p in PROMPTS}) == len(PROMPTS)


def select(ids: list[str] | None) -> list[Prompt]:
    if not ids:
        return list(PROMPTS)
    by_id = {p.id: p for p in PROMPTS}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise ValueError(f"沒有這些 prompt：{unknown}")
    return [by_id[i] for i in ids]
