"""M5-Muse-B v1 題組。以 Transformers 5.27.0 的 AutoTokenizer 和 Meta
4bc2b405 的 chat_template.jinja 固定輸入，不經待測的 engine frontend。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.golden.prompts import PROMPTS, Prompt, _records

# 官方分詞器實際輸入長度，包含模板、起始符和工具說明。保留題序以利逐題重跑。
TOKEN_COUNTS = {
    "raw_short_en": 6,
    "raw_one_word": 2,
    "raw_code": 19,
    "raw_zh": 9,
    "raw_mixed": 42,
    "raw_repeat": 663,
    "chat_hello": 158,
    "raw_eos": 5,
    "chat_system": 170,
    "chat_multiturn": 189,
    "chat_zh": 162,
    "chat_code": 165,
    "chat_math_low": 165,
    "chat_math_think": 174,
    "chat_tool_weather": 696,
    "chat_tool_two": 756,
    "chat_tool_result": 787,
    "chat_json": 171,
    "chat_long_doc": 2284,
    "raw_long": 2515,
}
CASE_IDS = tuple(TOKEN_COUNTS)
LONG_IDS = ("chat_long_doc", "raw_long")
MIXED_IDS = tuple(name for name in CASE_IDS if name not in LONG_IDS)
MUSE_SHA256 = "6c1ee5987cbd17d40a251c698a4eaa4d2e8bb3fcf9c891ceacf44e9409413ee9"
TINY_SHA256 = "389aaf06eebaaf600949efab44f5bb348324eb4052f8d166e459e21475e3bc13"


def muse_prompts() -> tuple[Prompt, ...]:
    """沿用 17 題文字。Muse 無 off 模式，改測輸入中的 EOS，兩篇長文另定長度。"""
    by_id = {p.id: p for p in PROMPTS}
    by_id["raw_eos"] = Prompt("raw_eos", "raw", text="Hello<|end_of_text|>Bonjour")
    by_id["raw_long"] = Prompt("raw_long", "raw", text=_records(76))
    question = "Which city does record 0042 belong to, and what goods does it hold?"
    by_id["chat_long_doc"] = Prompt(
        "chat_long_doc",
        "chat",
        messages=({"role": "user", "content": _records(64) + "\n\n" + question},),
    )
    return tuple(by_id[name] for name in CASE_IDS)


def template_kwargs(name: str) -> dict[str, str]:
    # Muse 的 effort 和 Qwen 的 Prompt.thinking 不同，禁止沿用 Qwen 的 off 設定。
    return {
        "current_date": "2027-01-01",
        "reasoning_effort": "high" if name == "chat_math_think" else "low",
    }


def _verify(cases: dict[str, list[int]], expected: str) -> None:
    if tuple(cases) != CASE_IDS:
        raise ValueError("Muse 題號或順序不符")
    for name, tokens in cases.items():
        if len(tokens) != TOKEN_COUNTS[name]:
            raise ValueError(f"Muse {name} 輸入長度錯誤 {len(tokens)}")
    # 指紋含題號、順序和每個輸入編號。長度相同但內容改變也要停止。
    digest = hashlib.sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest()
    if digest != expected:
        raise ValueError(f"Muse 題組輸入編號摘要不符 {digest}")


def muse_cases(root: Path) -> dict[str, list[int]]:
    """從已備妥的快照重建 20 題真實輸入編號，不載入模型權重。"""
    from transformers import AutoTokenizer

    from tools.muse_preflight import verify_metadata

    verify_metadata(root)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    cases = {}
    for p in muse_prompts():
        if p.kind == "raw":
            ids = tok(p.text).input_ids
        else:
            ids = tok.apply_chat_template(
                list(p.messages),
                tools=list(p.tools) if p.tools else None,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                **template_kwargs(p.id),
            ).input_ids
        cases[p.id] = list(ids)
    _verify(cases, MUSE_SHA256)
    return cases


def _tiny_ids(tokens: list[int]) -> list[int]:
    # 只縮詞表，保留每一個位置。不同文字會碰撞，所以不能用來驗語意。
    # 0..3 依序保留給 pad、BOS、EOS、EOT。254/255 留給影像相關標記。
    special = {200018: 0, 200000: 1, 200001: 2, 200008: 3}
    return [special.get(token, 4 + token % 250) for token in tokens]


def tiny_cases(root: Path) -> dict[str, list[int]]:
    """映射至 256 個編號的微型模型。兩篇長文仍實際跨過 2,048 個位置。"""
    cases = {name: _tiny_ids(ids) for name, ids in muse_cases(root).items()}
    _verify(cases, TINY_SHA256)
    return cases
