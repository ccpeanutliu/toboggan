"""Pure-text Muse Glimmer 1.5 input contract. Never execute a tool.

Reference: Meta snapshot 4bc2b405, chat_template.jinja and Transformers 5.27.0
apply_chat_template. Use the original template to escape text, render ATEM and
encode control markers. Validate history before Jinja can silently drop a role
or mistake an unresolved call ID for a tool name.
"""

from __future__ import annotations

import json
import re
from datetime import date

from jinja2.exceptions import TemplateError

from engine.frontend.tokenizer import Tokenizer

_TYPES = {
    "null": (type(None),),
    "string": (str,),
    "boolean": (bool,),
    "number": (int, float),
    "integer": (int,),
    "array": (list,),
    "object": (dict,),
}
_KEYS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "description",
    "title",
    "default",
}


def valid_tool_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and name not in ("self", "commentary", "user")
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is not None
    )


def _check_schema(schema: dict, *, root=False) -> None:
    if not isinstance(schema, dict) or schema.keys() - _KEYS:
        raise ValueError("unsupported Muse tool schema")
    kind = schema.get("type", "object" if root else None)
    kinds = kind if isinstance(kind, list) else [kind]
    if root and kind != "object":
        raise ValueError("Muse tool parameters must be an object schema")
    if "type" in schema and (
        not kinds or any(not isinstance(k, str) or k not in _TYPES for k in kinds)
    ):
        raise ValueError("unsupported Muse parameter type")
    props = schema.get("properties", {})
    required = schema.get("required", [])
    if (
        not isinstance(props, dict)
        or not all(isinstance(k, str) and k for k in props)
        or not isinstance(required, list)
        or not all(isinstance(k, str) and k in props for k in required)
        or not isinstance(schema.get("additionalProperties", True), bool)
    ):
        raise ValueError("invalid Muse tool properties")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("expected nonempty enum")
    for child in props.values():
        _check_schema(child)
    if "items" in schema:
        _check_schema(schema["items"])


def _check_value(value, schema: dict, *, root=False) -> None:
    kind = schema.get("type")
    if kind is not None:
        kinds = kind if isinstance(kind, list) else [kind]
        if not any(type(value) in _TYPES[t] for t in kinds):
            raise ValueError("wrong Muse tool argument type")
    if "enum" in schema and not any(type(value) is type(v) and value == v for v in schema["enum"]):
        raise ValueError("Muse tool argument outside enum")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if set(schema.get("required", [])) - value.keys():
            raise ValueError("missing required Muse tool argument")
        # The template inserts additionalProperties:false for a top-level function.
        if not schema.get("additionalProperties", not root) and value.keys() - props.keys():
            raise ValueError("unexpected Muse tool argument")
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("expected string argument keys")
            _check_value(v, props.get(k, {}))
    elif isinstance(value, list):
        for item in value:
            _check_value(item, schema.get("items", {}))


def _json_value(value) -> None:
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("invalid Muse JSON value") from exc


def validate_arguments(arguments: dict, schema: dict) -> None:
    """Validate the supported JSON schema subset without coercing caller values."""
    if not isinstance(arguments, dict):
        raise ValueError("expected a JSON object for Muse tool arguments")
    _json_value(arguments)
    _check_schema(schema, root=True)
    _check_value(arguments, schema, root=True)


def _function(item) -> dict:
    fn = item.get("function") if isinstance(item, dict) and item.get("type") == "function" else None
    if not isinstance(fn, dict) or not valid_tool_name(fn.get("name")):
        raise ValueError("invalid Muse function tool or name")
    return fn


def muse_tools(tools) -> dict[str, dict]:
    """Map declared OpenAI function names to parameter schemas for both directions."""
    if tools is None:
        return {}
    if not isinstance(tools, (tuple, list)):
        raise ValueError("expected a list of Muse tools")
    _json_value(tools)
    result = {}
    for item in tools:
        fn = _function(item)
        name = fn["name"]
        if (
            name in result
            or not isinstance(fn.get("description", ""), str)
            or fn.get("defer_loading")
        ):
            raise ValueError("duplicate or unsupported Muse function")
        schema = fn.get("parameters", {})
        _check_schema(schema, root=True)
        result[name] = schema
    return result


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate Muse argument")
        result[name] = value
    return result


def _content(value):
    if isinstance(value, str):
        return value
    if (
        isinstance(value, list)
        and value
        and all(
            isinstance(part, dict)
            and part.get("type") in ("text", "input_text", "output_text")
            and isinstance(part.get("text"), str)
            for part in value
        )
    ):
        return value
    raise ValueError("Muse only supports text content")


def _history(messages, schemas):
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("expected nonempty Muse messages")
    pending = {}
    seen = set()
    history = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "user",
            "system",
            "developer",
            "assistant",
            "tool",
        ):
            raise ValueError("invalid Muse message role")
        role = msg["role"]
        allowed = {"role", "content", "name"}
        if role == "assistant":
            allowed.update(("reasoning", "reasoning_content", "tool_calls"))
        if role == "tool":
            allowed.add("tool_call_id")
        if msg.keys() - allowed:
            raise ValueError("unsupported Muse message fields")
        if role != "tool" and pending:
            raise ValueError("missing Muse tool results")
        calls = msg.get("tool_calls")
        if calls is not None and (role != "assistant" or not isinstance(calls, list)):
            raise ValueError("expected assistant tool_calls list")
        value = msg.get("content")
        item = {"role": role, "content": "" if value is None and calls else _content(value)}
        if role == "assistant":
            reason = msg.get("reasoning_content") or msg.get("reasoning")
            if reason is not None:
                if not isinstance(reason, str):
                    raise ValueError("invalid Muse reasoning")
                item["reasoning_content"] = reason
        if calls:
            item["tool_calls"] = []
            for call in calls:
                fn = _function(call)
                name = fn["name"]
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id in seen:
                    raise ValueError("missing or duplicate Muse tool call ID")
                if schemas and name not in schemas:
                    raise ValueError("undeclared Muse tool")
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args, object_pairs_hook=_unique)
                    except (ValueError, RecursionError) as exc:
                        raise ValueError("invalid Muse function arguments") from exc
                validate_arguments(args, schemas.get(name, {"additionalProperties": True}))
                item["tool_calls"].append(
                    {
                        "type": "function",
                        "id": call_id,
                        "function": {"name": name, "arguments": args},
                    }
                )
                pending[call_id] = name
                seen.add(call_id)
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if call_id is None:
                matches = [k for k, name in pending.items() if name == msg.get("name")]
                if len(matches) != 1:
                    raise ValueError("ambiguous or unmatched Muse tool result")
                call_id = matches[0]
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError("unmatched Muse tool call ID")
            name = pending.pop(call_id)
            if msg.get("name", name) != name:
                raise ValueError("wrong Muse tool result name")
            item.update(name=name, tool_call_id=call_id)
        history.append(item)
    if pending:
        raise ValueError("missing Muse tool results")
    return history


def muse_chat_prompt(
    tokenizer: Tokenizer, messages, *, tools=None, reasoning_effort=None, chat_template_kwargs=None
) -> list[int]:
    """Convert OpenAI text messages to IDs. Keep HF's default effort/date unless specified."""
    if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
        raise ValueError("expected a Muse template options object")
    options = dict(chat_template_kwargs or {})
    if options.keys() - {"current_date", "cutoff_date", "reasoning_effort"}:
        raise ValueError("unsupported Muse template option")
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    if options.get("reasoning_effort", "xhigh") not in ("low", "medium", "high", "xhigh"):
        raise ValueError("invalid Muse reasoning_effort")
    for key in ("current_date", "cutoff_date"):
        if key in options:
            value = options[key]
            if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
                raise ValueError("expected an ISO calendar date")
    history = _history(messages, muse_tools(tools))
    _json_value(history)
    try:
        return tokenizer.apply_chat_template(
            history, tools=tools, add_generation_prompt=True, **options
        )
    except TemplateError as exc:
        raise ValueError("Muse chat template rejected the conversation") from exc
