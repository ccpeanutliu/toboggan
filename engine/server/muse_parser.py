"""Text-only Muse recipient and ATEM parser, following Meta 4bc2b405 chat_template.jinja.

The prompt already ends with <|start|>assistant. Only explicit user/commentary
bodies stream to the client. Discard private text immediately and never fall
back to raw model output. ATEM is not XML: string values may contain raw <, &,
line breaks or spaces. Tools are parsed and validated here, never executed.
"""

import json
import re

from engine.frontend.muse import muse_tools, validate_arguments
from engine.server.parser import ParsedDelta, ParsedOutput, ToolCall
from engine.server.schema_coerce import extract_types_from_schema

_START = "<|start|>assistant"
_MESSAGE = "<|message|>"
_EOM = "<|eom|>"
_ENDS = (_EOM, "<|eot|>", "<|end_of_text|>")
_HEADER = re.compile(r" to=([a-zA-Z0-9_-]{1,64})")
_OPEN = re.compile(r'<atem:function_calls>\s*<atem:invoke name="([^"<>]+)">\s*')
_PARAMETER = re.compile(r'<atem:parameter name="([^"<>]+)">')
_CLOSE = re.compile(r"</atem:invoke>\s*</atem:function_calls>\s*")
_PARAM_END = "</atem:parameter>"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate ATEM object key")
        result[key] = value
    return result


def _atem(body: str, recipient: str, schema: dict) -> ToolCall:
    body = body.lstrip()
    opening = _OPEN.match(body)
    if not opening or opening[1] != recipient:
        raise ValueError("ATEM function does not match recipient")
    pos = opening.end()
    args = {}
    while match := _PARAMETER.match(body, pos):
        # Reverse exactly the template's esc_attr substitutions, once.
        name = (
            match[1]
            .replace("&quot;", '"')
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
        )
        end = body.find(_PARAM_END, match.end())
        if end < 0 or name in args:
            raise ValueError("missing closing tag or duplicate ATEM parameter")
        raw = body[match.end() : end]
        if "<atem:" in raw or "</atem:" in raw:
            raise ValueError("nested ATEM parameter")
        types = extract_types_from_schema(schema.get("properties", {}).get(name))
        if "string" in types and not ("null" in types and raw == "null"):
            args[name] = raw
        else:
            args[name] = json.loads(raw, object_pairs_hook=_unique)
        pos = end + len(_PARAM_END)
        while pos < len(body) and body[pos].isspace():
            pos += 1
    if not _CLOSE.fullmatch(body, pos):
        raise ValueError("expected exactly one closed ATEM invocation")
    validate_arguments(args, schema)
    return ToolCall(recipient, json.dumps(args, allow_nan=False, ensure_ascii=False))


class MuseOutputParser:
    def __init__(self, *, tools: list[dict] | None = None, keep_tool_calls: bool = True):
        self._tools = muse_tools(tools)
        self.keep_tool_calls = keep_tool_calls
        self.invalid = False
        self._recipient = None
        self._buf = ""
        self._first = True
        self._closed = False
        self._content: list[str] = []
        self._body: list[str] = []
        self.tool_calls: list[ToolCall] = []

    @property
    def in_reasoning(self) -> bool:
        return self._recipient == "self"

    def _reject(self):
        self.invalid = self._closed = True
        self._recipient = None
        self._buf = ""
        self._body.clear()

    def _text(self, text: str, delta: ParsedDelta):
        if not text:
            return
        if self._recipient in ("user", "commentary"):
            self._content.append(text)
            delta.content += text
        elif self._recipient in self._tools and self.keep_tool_calls:
            self._body.append(text)

    def _end_message(self, delta: ParsedDelta):
        name = self._recipient
        if name in self._tools and self.keep_tool_calls:
            try:
                call = _atem("".join(self._body), name, self._tools[name])
            except (ValueError, RecursionError):
                self.invalid = True
            else:
                self.tool_calls.append(call)
                delta.tool_calls.append(call)
        self._body.clear()
        self._recipient = None

    def feed(self, text: str) -> ParsedDelta:
        """Emit confirmed public text immediately, holding only possible control suffixes."""
        delta = ParsedDelta()
        if self._closed:
            return delta
        self._buf += text
        while self._buf:
            if self._recipient is None:
                header, sep, rest = self._buf.partition(_MESSAGE)
                if not sep:
                    if len(header) > len(_START) + 68 + len(_MESSAGE):
                        self._reject()
                    break
                if not self._first and not header.startswith(_START):
                    self._reject()
                    break
                match = _HEADER.fullmatch(header.removeprefix(_START))
                if not match:
                    self._reject()
                    break
                self._first = False
                self._recipient = match[1]
                if (
                    self._recipient not in ("self", "user", "commentary")
                    and self._recipient not in self._tools
                ):
                    self.invalid = True
                self._buf = rest
                continue

            marker = self._buf.find("<|")
            if marker < 0:
                # A final '<' may be the first character of a split control.
                count = len(self._buf) - int(self._buf.endswith("<"))
                self._text(self._buf[:count], delta)
                self._buf = self._buf[count:]
                break
            self._text(self._buf[:marker], delta)
            self._buf = self._buf[marker:]
            end = next((term for term in _ENDS if self._buf.startswith(term)), None)
            if end is None:
                if not any(term.startswith(self._buf) for term in _ENDS):
                    self._reject()
                break
            self._end_message(delta)
            self._buf = self._buf[len(end) :]
            if end != _EOM:
                self._closed = True
                self._buf = ""
                break
        return delta

    def finish(self, *, truncated: bool = False) -> ParsedDelta:
        """Normal EOS is stripped by OutputProcessor. Never salvage a truncated call."""
        delta = ParsedDelta()
        if not self._closed:
            if self._buf == "<" and self._recipient in ("user", "commentary"):
                self._text(self._buf, delta)
                self._buf = ""
            if self._buf or (truncated and self._recipient in self._tools):
                self._reject()
            else:
                self._end_message(delta)
                self._closed = True
        return delta

    def result(self) -> ParsedOutput:
        return ParsedOutput(None, "".join(self._content) or None, list(self.tool_calls))
