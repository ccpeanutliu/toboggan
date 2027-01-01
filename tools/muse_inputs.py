"""Muse Glimmer 1.5 文字輸入的離線對照，供 tools.muse_preflight 完成檔案核對後呼叫。

依 Meta BF16 4bc2b405 的 tokenizer.json、chat_template.jinja、generation_config.json
與 Transformers 5.27.0 的 apply_chat_template。只保留輸入編號的摘要，無須載入模型。
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from jinja2.exceptions import TemplateError

from engine.frontend.tokenizer import Tokenizer
from tools.golden.prompts import PROMPTS

# 模板預設會讀系統時間。固定日期避免隔天相同文字的輸入編號改變。
_TEMPLATE = {"current_date": "2027-01-01", "reasoning_effort": "low"}
_CONTROLS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|finetune_right_pad|>": 200018,
    "<|start|>": 200022,
    "<|message|>": 200023,
}
# 從上述快照直接取得的 HF input_ids，序列化為無空白的 JSON 陣列後計算 SHA-256。
_EXPECTED = {
    "raw_one_word": "21200b365416d64bfbed50329397edd17aa6db6c357c9de2d6428711ef56a7c1",
    "chat_zh": "0d54041ed8e5f50eba3b661e7c3b3566130f674cb9cd83f04f707290a6349a34",
    "chat_multiturn": "6aa2b3a2e0105936158ee0cbb6f6787363737a649cabeaa4bc1181271d43793c",
    "chat_tool_result": "dcbbe855f8149743d0b16df34bac7eb553d6e9283faf073fa090186af0c9ca40",
}


def _controls(root: Path, tok: Tokenizer) -> dict:
    text = json.loads((root / "config.json").read_text())["text_config"]
    generation = json.loads((root / "generation_config.json").read_text())
    for token, expected_id in _CONTROLS.items():
        if tok.encode(token, add_special_tokens=False) != [expected_id]:
            raise ValueError(f"Muse 控制編號錯誤 {token}")
    if text["vocab_size"] != tok.vocab_size or tok.vocab_size != 202048:
        raise ValueError("Muse vocab_size 不符")
    for key, value in (
        ("bos_token_id", 200000),
        ("eos_token_id", 200001),
        ("pad_token_id", 200018),
    ):
        if getattr(tok.hf, key) != value or text.get(key) != value:
            raise ValueError(f"Muse {key} 與分詞器不符")
    # 模型的單一 EOS 與生成設定的兩個停止符不同。eom 只切分同一輪的多則訊息。
    if (
        generation.get("bos_token_id") != 200000
        or generation.get("pad_token_id") != 200018
        or generation.get("eos_token_id") != [200001, 200008]
    ):
        raise ValueError("Muse generation_config 的起始、填充或停止編號錯誤")
    return {"control_ids": _CONTROLS, "stop_ids": generation["eos_token_id"]}


def _invalid_cases(tok: Tokenizer, tool_messages: tuple[dict, ...]) -> list[str]:
    invalid = deepcopy(tool_messages)
    invalid[1]["tool_calls"][0]["function"]["arguments"] = '{"city":"Taipei"}'
    cases = [
        ("string_arguments", invalid, {}, "arguments to be a dict"),
        ("missing_tool_name", [{"role": "tool", "content": "24"}], {}, "tool message has no name"),
        (
            "unsupported_effort",
            tool_messages[:1],
            {"reasoning_effort": "off"},
            "Unsupported reasoning_effort",
        ),
    ]
    rejected = []
    for name, messages, kwargs, error in cases:
        try:
            tok.apply_chat_template(messages, **(_TEMPLATE | kwargs))
        except TemplateError as exc:
            if error in str(exc):
                rejected.append(name)
                continue
            raise ValueError(f"Muse {name} 未觸發預期的模板錯誤") from exc
        raise ValueError(f"Muse 模板意外接受 {name}")
    return rejected


def probe_inputs(root: Path) -> dict:
    """以真實模板和分詞器重跑固定範例，不執行工具，也不載入遠端程式碼。"""
    tok = Tokenizer(root)
    controls = _controls(root, tok)
    prompts = {p.id: p for p in PROMPTS}
    passed = {}
    for name, expected in _EXPECTED.items():
        prompt = prompts[name]
        if prompt.kind == "raw":
            ids = tok.encode(prompt.text)
        else:
            ids = tok.apply_chat_template(prompt.messages, tools=prompt.tools, **_TEMPLATE)
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if digest != expected:
            raise ValueError(f"Muse {name} 輸入編號不符，實際 SHA-256 {digest}")
        passed[name] = {"tokens": len(ids), "sha256": digest}
    return {
        **controls,
        "template_kwargs": _TEMPLATE,
        "prompts": passed,
        "rejected": _invalid_cases(tok, prompts["chat_tool_result"].messages),
    }
