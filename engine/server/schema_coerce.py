# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# 移植自 vLLM v0.35.0（見 THIRD_PARTY.md）：
# - `_is_json_finite`、`extract_types_from_schema`、`_TYPE_ALIASES`、`coerce_to_schema_type`：
#   vllm/tool_parsers/utils.py:211-222、1117-1279，逐字照抄。
# - `coerce_value`、`coerce_dict`：vllm/parser/engine/parser_engine.py:337-391 的
#   `ParserEngine._coerce_value` / `_coerce_dict`，改成模組層函式。
# - `fix_arg_types`：同檔 481-506 的 `_fix_arg_types`；`find_tool_properties` 簡化成只認 OpenAI chat 的
#   `{"type": "function", "function": {...}}` 格式（本引擎只有 /v1/chat/completions 會帶 tools）。
"""qwen3_coder tool parser 的參數型別轉換：模型輸出的參數都是字串，依 tool 的 JSON schema 轉成對應型別。"""

from __future__ import annotations

import json
import math
from typing import Any


def _is_json_finite(obj: Any) -> bool:
    """Whether *obj* can be serialized to valid JSON.

    `json.dumps(..., allow_nan=False)` raises `ValueError` on any
    non-finite float (`inf`/`-inf`/`nan`) anywhere in the value, so this
    detects non-finite floats nested inside parsed lists/dicts too.
    """
    try:
        json.dumps(obj, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def extract_types_from_schema(schema: Any) -> list[str]:
    """Extract all possible type strings from a JSON Schema definition.

    Handles `type` (string or list), `enum` value inference, and
    recursive `anyOf`/`oneOf`/`allOf`.  Returns `["string"]`
    when no type information can be determined.
    """
    if schema is None or not isinstance(schema, dict):
        return ["string"]

    types: set[str] = set()

    if "type" in schema:
        type_value = schema["type"]
        if isinstance(type_value, str):
            types.add(type_value)
        elif isinstance(type_value, list):
            for t in type_value:
                if isinstance(t, str):
                    types.add(t)

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        for value in schema["enum"]:
            if value is None:
                types.add("null")
            elif isinstance(value, bool):
                types.add("boolean")
            elif isinstance(value, int):
                types.add("integer")
            elif isinstance(value, float):
                types.add("number")
            elif isinstance(value, str):
                types.add("string")
            elif isinstance(value, list):
                types.add("array")
            elif isinstance(value, dict):
                types.add("object")

    for choice_field in ("anyOf", "oneOf", "allOf"):
        if choice_field in schema and isinstance(schema[choice_field], list):
            for choice in schema[choice_field]:
                types.update(extract_types_from_schema(choice))

    return list(types) if types else ["string"]


_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "int": "integer",
    "int32": "integer",
    "int64": "integer",
    "uint": "integer",
    "uint32": "integer",
    "uint64": "integer",
    "long": "integer",
    "short": "integer",
    "unsigned": "integer",
    "float": "number",
    "float32": "number",
    "float64": "number",
    "double": "number",
    "bool": "boolean",
    "dict": "object",
    "arr": "array",
    "list": "array",
    "sequence": "array",
}


def coerce_to_schema_type(value: str, schema_type: str | list[str]) -> Any:
    """Best-effort coercion of a raw string value to a JSON Schema type.

    Tries each type in priority order (null > integer > number > boolean >
    object > array > string) and returns the first successful coercion.
    Falls back to the original string when no coercion succeeds.
    """
    if isinstance(schema_type, str):
        schema_type = [schema_type]

    normalized_types = {
        _TYPE_ALIASES.get(key, key) for t in schema_type for key in [t.strip().lower()]
    }

    # Priority: null > integer > number > boolean > object > array > string
    type_priority = [
        "null",
        "integer",
        "number",
        "boolean",
        "object",
        "array",
        "string",
    ]

    for candidate_type in type_priority:
        if candidate_type not in normalized_types:
            continue

        if candidate_type == "null":
            if value.lower() == "null":
                return None
            continue
        if candidate_type == "string":
            return value
        if candidate_type == "integer":
            try:
                return int(value)
            except (ValueError, TypeError):
                continue
        if candidate_type == "number":
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
            try:
                val = float(value)
            except (ValueError, TypeError):
                continue
            if not math.isfinite(val):
                # inf/-inf/nan are not valid JSON numbers. Fall through so
                # the value is preserved as a string.
                continue
            return val if val != int(val) else int(val)
        if candidate_type == "boolean":
            lower_val = value.lower().strip()
            if lower_val in ("true", "1"):
                return True
            if lower_val in ("false", "0"):
                return False
            continue
        if candidate_type in ("object", "array"):
            try:
                parsed = json.loads(value)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
            if _is_json_finite(parsed):
                return parsed
            # Non-finite floats (e.g. "[1e999]" -> [inf]) cannot be
            # serialized back to valid JSON; preserve the raw string.
            continue

    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value
    # Reject non-finite results which json.dumps would render as invalid JSON.
    if not _is_json_finite(parsed):
        return value
    return parsed


def coerce_value(value: object, schema: dict) -> tuple[object, bool]:
    """Coerce a single value according to its schema. Returns `(coerced_value, changed)`."""
    if isinstance(value, str):
        types = extract_types_from_schema(schema)
        coerced = coerce_to_schema_type(value, types)
        if coerced is not value:
            return coerced, True
        return value, False

    if isinstance(value, dict):
        nested_props = schema.get("properties")
        if isinstance(nested_props, dict):
            _, changed = coerce_dict(value, nested_props)
            return value, changed
        return value, False

    if isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            changed = False
            for i, item in enumerate(value):
                coerced, item_changed = coerce_value(item, items_schema)
                if item_changed:
                    value[i] = coerced
                    changed = True
            return value, changed
        return value, False

    types = extract_types_from_schema(schema)
    as_str = json.dumps(value, ensure_ascii=False)
    coerced = coerce_to_schema_type(as_str, types)
    if type(coerced) is not type(value) or coerced != value:
        return coerced, True
    return value, False


def coerce_dict(args: dict, properties: dict) -> tuple[dict, bool]:
    """Coerce all values in *args* using *properties* schemas."""
    changed = False
    for key, value in args.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        coerced, val_changed = coerce_value(value, prop)
        if val_changed:
            args[key] = coerced
            changed = True
    return args, changed


def find_tool_properties(tools: list[dict] | None, tool_name: str) -> dict:
    """Find a tool by name and return its properties dict, or {}."""
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == tool_name:
            return (fn.get("parameters") or {}).get("properties", {}) or {}
    return {}


def fix_arg_types(args_json: str, func_name: str, tools: list[dict] | None) -> str:
    """Correct parameter types using the tool schema; re-serialize only if something changed."""
    if not tools or not func_name:
        return args_json
    try:
        args = json.loads(args_json)
    except (json.JSONDecodeError, ValueError):
        return args_json
    if not isinstance(args, dict):
        return args_json

    properties = find_tool_properties(tools, func_name)
    if not properties:
        return args_json

    _, changed = coerce_dict(args, properties)

    if changed:
        return json.dumps(args, ensure_ascii=False)
    return args_json
