"""OpenAI 相容的 HTTP server（M3）：/v1/chat/completions、/v1/completions、/v1/models、/health、/metrics。

response 與串流 chunk 的欄位照 vLLM v0.35.0（規格與出處見 docs/devlog/2026-12-09-m3-openai-server.md）。
M0 的 fixture 錄好以後，以 fixture 為準（計畫第 9 節）；目前標成「推測」的格式都要拿 fixture 對過。
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from engine.frontend.muse import muse_chat_prompt
from engine.server.async_engine import AsyncEngine, EngineDead, EngineOverloaded, RequestStream
from engine.server.auth import BearerAuth, key_digest
from engine.server.messages import normalize_messages
from engine.server.metrics import CONTENT_TYPE, Metrics
from engine.server.muse_parser import MuseOutputParser
from engine.server.output import OutputProcessor
from engine.server.parser import Qwen3OutputParser, prompt_starts_in_reasoning
from engine.server.protocol import (
    APIError,
    ChatCompletionRequest,
    CompletionRequest,
    build_sampling,
    error_body,
    error_from_exception,
    json_body_error,
    overloaded_error,
    parse_request,
    resolve_max_tokens,
    stop_strings,
)

log = logging.getLogger("engine.server")


def random_uuid() -> str:
    """vllm/utils/__init__.py：16 個小寫 hex。"""
    return secrets.token_hex(8)


def _token_id(hf, token: str) -> int | None:
    """查單一 atomic special token 的 id；找不到或落回 unk_token_id 時回傳 None。"""
    tid = hf.convert_tokens_to_ids(token)
    if not isinstance(tid, int):
        return None
    unk_id = getattr(hf, "unk_token_id", None)
    if unk_id is not None and tid == unk_id and token != getattr(hf, "unk_token", None):
        return None
    return tid


@dataclass
class ServerConfig:
    served_names: list[str]  # 第一個用在 response 的 model 欄位與 metrics label
    model_root: str  # --model 的值（/v1/models 的 root）
    max_model_len: int
    reasoning_parser: str | None = None  # "qwen3" 或 None
    tool_parser: str | None = None  # "qwen3_coder" 或 None（只有 enable_auto_tool_choice 時才有）
    generation_defaults: dict = field(default_factory=dict)
    fingerprint: str | None = None
    muse: bool = False

    def __post_init__(self):
        if self.muse and (
            self.reasoning_parser is not None or self.tool_parser not in (None, "muse")
        ):
            raise ValueError("Muse requires its own recipient parser and optional muse tool parser")
        if not self.muse and self.tool_parser == "muse":
            raise ValueError("the muse tool parser requires a Muse model")


class Server:
    def __init__(self, config: ServerConfig, async_engine: AsyncEngine, tokenizer):
        self.cfg = config
        self.engine = async_engine
        self.tok = tokenizer
        self.metrics = Metrics(config.served_names[0], config.max_model_len)
        self.created = int(time.time())
        hf = tokenizer.hf
        # 輸出 detokenizer 用獨立副本，避免輸入 tokenizer 在背景執行緒變動狀態時互相干擾
        self.output_hf = copy.deepcopy(hf)
        if config.muse:
            self.muse_stop_ids = {
                token
                for token in (
                    _token_id(hf, "<|eot|>"),
                    _token_id(hf, "<|end_of_text|>"),
                    getattr(hf, "eos_token_id", None),
                )
                if token is not None
            }
            return
        self.special_ids = {
            k: _token_id(hf, t)
            for k, t in (
                ("think_start", "<think>"),
                ("think_end", "</think>"),
                ("im_start", "<|im_start|>"),
                ("im_end", "<|im_end|>"),
            )
        }
        # 假設 <think>、</think>、<tool_call> 為 tokenizer 的 atomic token（Qwen3 與 tiny 皆如此）；
        # 若 tokenizer 缺少這些標記或把它們拆成多個 subword，token 級追蹤不會誤判 unk_token_id，但無法偵測被拆開的標記。
        tool_call_id = _token_id(hf, "<tool_call>")
        self.reasoning_end_ids = {
            i for i in (self.special_ids["think_end"], tool_call_id) if i is not None
        }
        self.reasoning_markers = {
            i
            for i in (self.special_ids["think_start"], self.special_ids["think_end"], tool_call_id)
            if i is not None
        }

    @property
    def model_name(self) -> str:
        return self.cfg.served_names[0]

    # ---- 共用 ----

    def check_model(self, name: str | None) -> None:
        """vllm/entrypoints/serve/engine/serving.py:49-94：沒給 model 或空字串都接受。"""
        if not name or name in self.cfg.served_names:
            return
        shown = name if len(name) <= 256 else name[:256] + "..."
        raise APIError(
            f"The model `{shown}` does not exist. Valid aliases: {', '.join(self.cfg.served_names)}.",
            status=404,
            err_type="NotFoundError",
            param="model",
        )

    def submit(self, prompt_ids: list[int], params) -> RequestStream:
        try:
            return self.engine.submit(prompt_ids, params)
        except EngineOverloaded:
            self.metrics.rejected.inc()
            raise overloaded_error() from None
        except EngineDead:
            raise APIError(
                "Internal server error", status=500, err_type="InternalServerError"
            ) from None
        except ValueError as exc:
            raise APIError(str(exc)) from None

    def start(self, prompt_ids: list[int], params, stop: list[str], parser) -> Generation:
        stream = self.submit(prompt_ids, params)
        try:
            return Generation(self, stream, stop, parser)
        except BaseException:
            stream.abort()
            raise

    def finish_log(
        self, rid, stream: RequestStream, reason: str, num_output: int, max_tokens: int
    ) -> None:
        t = stream.times
        if t.finished is None:
            t.finished = time.monotonic()
        n_prompt = len(stream.seq.prompt_ids)
        self.metrics.observe_request(t, reason, n_prompt, num_output, max_tokens)

        def secs(a, b):
            return f"{b - a:.3f}s" if a is not None and b is not None else "-"

        # 每個 request 一行（計畫第 10 節）
        log.info(
            "request %s finished=%s prompt_tokens=%d output_tokens=%d queue=%s ttft=%s e2e=%s "
            "preemptions=%d prefix_hit_tokens=%d",
            rid, reason, n_prompt, num_output,
            secs(t.arrival, t.first_scheduled), secs(t.arrival, t.first_token), secs(t.arrival, t.finished),
            stream.seq.num_preemptions, stream.seq.prefix_hit_tokens,
        )  # fmt: skip


# ---- request 的一次產生：detokenize、stop 字串、parser ----


class Generation:
    """一個 request 的輸出狀態：把 engine 的 StepUpdate 轉成文字、reasoning、tool call。"""

    def __init__(
        self,
        server: Server,
        stream: RequestStream,
        stop: list[str],
        parser: Qwen3OutputParser | MuseOutputParser | None,
    ):
        self.server = server
        self.stream = stream
        # Muse recipient controls are special tokens: stripping them would destroy
        # the boundary between private text and the public answer.
        self.out = OutputProcessor(
            server.output_hf,
            stop=stop,
            prompt_ids=stream.seq.prompt_ids,
            skip_special_tokens=not isinstance(parser, MuseOutputParser),
        )
        self.parser = parser
        # 獨立於 OutputProcessor 的 stop 緩衝追蹤 reasoning 狀態，避免長 stop 字串讓
        # parser.in_reasoning 落後於 token id。初始狀態直接取自 parser（反映 prompt 與設定），
        # 之後依 Qwen3 parser 規則：忽略開頭 <think>，遇到 </think> 或 <tool_call> 即結束且不再重開。
        self._in_reasoning = parser is not None and parser.in_reasoning
        self.num_output = 0  # 算進 usage 的 token 數（碰到 stop 字串後的不算）
        self.reasoning_tokens = 0
        self.finish_reason: str | None = None
        self.stop_reason: str | int | None = None
        self.error: BaseException | None = None
        self.closed = False  # _finish 做過了沒有

    async def updates(self) -> AsyncIterator[tuple[str, str, list, bool]]:
        """每次 yield (reasoning, content, tool_calls, finished)。"""
        async for u in self.stream:
            reasoning = content = ""
            calls: list = []
            final = u.finished
            last = len(u.new_token_ids) - 1
            for i, t in enumerate(u.new_token_ids):
                # 以 eos 或 stop token 結束：那個 token 不輸出文字，但算進 completion_tokens（和 vLLM 相同）
                d = self.out.add_tokens(
                    [t], stop_terminated=final and i == last and u.finish_reason == "stop"
                )
                self.num_output += 1
                if self._in_reasoning:
                    if t in self.server.reasoning_end_ids:
                        self._in_reasoning = False
                    elif t not in self.server.reasoning_markers:
                        self.reasoning_tokens += 1
                r, c, k = self._parse(d.text)
                reasoning, content, calls = reasoning + r, content + c, calls + k
                if d.stopped_by is not None:
                    # stop 字串：vLLM 的 detokenizer 在這裡結束 request（finish_reason "stop"，stop_reason 是字串）
                    self.stream.abort()
                    self.finish_reason, self.stop_reason = "stop", d.stopped_by
                    final = True
                    break
            if final and self.finish_reason is None:
                self.finish_reason = u.finish_reason or "stop"
                self.error = u.error
            if final:
                tail = self.out.add_tokens([], final=True)
                r, c, k = self._parse(tail.text)
                reasoning, content, calls = reasoning + r, content + c, calls + k
                if self.parser is not None:
                    if isinstance(self.parser, MuseOutputParser):
                        normal_end = (
                            self.finish_reason == "stop"
                            and self.stop_reason is None
                            and bool(u.new_token_ids)
                            and u.new_token_ids[-1] in self.server.muse_stop_ids
                        )
                        d = self.parser.finish(truncated=not normal_end)
                        if self.parser.invalid:
                            log.warning("Suppressed malformed or incomplete Muse output")
                    else:
                        d = self.parser.finish()
                    reasoning, content, calls = (
                        reasoning + d.reasoning,
                        content + d.content,
                        calls + d.tool_calls,
                    )
            yield reasoning, content, calls, final
            if final:
                return

    def _parse(self, text: str):
        if self.parser is None:
            return "", text, []
        if not text:
            return "", "", []
        d = self.parser.feed(text)
        return d.reasoning, d.content, d.tool_calls

    def usage(self, details: bool) -> dict:
        n_prompt = len(self.stream.seq.prompt_ids)
        u = {
            "prompt_tokens": n_prompt,
            "total_tokens": n_prompt + self.num_output,
            "completion_tokens": self.num_output,
        }
        u["completion_tokens_details"] = (
            {"reasoning_tokens": self.reasoning_tokens} if details else None
        )
        return u


def tool_call_json(call, index: int | None = None) -> dict:
    d = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }
    return {"index": index, **d} if index is not None else d


def build_app(server: Server, *, api_key: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        server.engine.start(asyncio.get_running_loop())
        try:
            yield
        finally:
            server.engine.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    if api_key is not None:
        app.add_middleware(BearerAuth, digest=key_digest(api_key))

    @app.exception_handler(APIError)
    async def _api_error(_req, exc: APIError):
        return JSONResponse(exc.body(), status_code=exc.status)

    # vLLM exception_handling/register.py 的第 3、4 層：沒有轉成 APIError 的例外
    async def _other_error(_req, exc: Exception):
        err = error_from_exception(exc)
        if err.status >= 500:
            log.error("unhandled error", exc_info=exc)
        return JSONResponse(err.body(), status_code=err.status)

    for exc_type in (ValueError, TypeError, OverflowError, NotImplementedError, Exception):
        app.add_exception_handler(exc_type, _other_error)

    async def read_json(request: Request):
        ctype = request.headers.get("content-type", "")
        if ctype.split(";")[0].strip().lower() != "application/json":
            raise json_body_error("Unsupported Media Type: Only 'application/json' is allowed")
        try:
            return json.loads(await request.body())
        except (ValueError, UnicodeDecodeError) as exc:
            raise json_body_error(f"JSON decode error: {exc}") from None

    def request_id(request: Request) -> str:
        return request.headers.get("X-Request-Id") or random_uuid()

    tok_lock = asyncio.Lock()

    async def run_tokenizer(fn, /, *args, **kwargs):
        """在背景執行緒執行同步輸入 tokenize，並以單一鎖序列化共享 HF tokenizer 的存取。"""
        await tok_lock.acquire()
        loop = asyncio.get_running_loop()
        call = functools.partial(fn, *args, **kwargs)
        try:
            fut = loop.run_in_executor(None, call)
        except BaseException:
            tok_lock.release()
            raise

        def _on_done(done_fut: asyncio.Future) -> None:
            try:
                if not done_fut.cancelled():
                    done_fut.exception()
            finally:
                tok_lock.release()

        fut.add_done_callback(_on_done)
        return await asyncio.shield(fut)

    # ---- /health、/v1/models、/metrics ----

    @app.get("/health")
    async def health():
        # vLLM：body 是空的；engine 死掉時 503（vllm/entrypoints/serve/instrumentator/health.py）
        return Response(status_code=200 if server.engine.healthy else 503)

    @app.get("/v1/models")
    async def models():
        cards = [
            {
                "id": name,
                "object": "model",
                "created": server.created,
                "owned_by": "vllm",  # 和 vLLM 相同，gateway 不用區分
                "root": server.cfg.model_root,
                "parent": None,
                "max_model_len": server.cfg.max_model_len,
                "permission": [
                    {
                        "id": f"modelperm-{random_uuid()}",
                        "object": "model_permission",
                        "created": server.created,
                        "allow_create_engine": False,
                        "allow_sampling": True,
                        "allow_logprobs": True,
                        "allow_search_indices": False,
                        "allow_view": True,
                        "allow_fine_tuning": False,
                        "organization": "*",
                        "group": None,
                        "is_blocking": False,
                    }
                ],
            }
            for name in server.cfg.served_names
        ]
        return JSONResponse({"object": "list", "data": cards})

    @app.get("/metrics")
    async def metrics():
        return Response(server.metrics.render(server.engine.stats()), media_type=CONTENT_TYPE)

    # ---- /v1/chat/completions ----

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await read_json(request)
        req: ChatCompletionRequest = parse_request(body, ChatCompletionRequest)
        if not req.messages:
            raise APIError("messages must be a non-empty list.", param="messages")
        server.check_model(req.model)
        tools = [t.model_dump(exclude_none=True) for t in req.tools] if req.tools else None
        tool_choice = _normalize_tool_choice(req.tool_choice, tools)
        if tools is not None and tool_choice == "auto" and server.cfg.tool_parser is None:
            raise APIError(
                '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'
            )

        if server.cfg.muse:
            # Replay our own completion messages without letting nullable response
            # placeholders bypass the strict Muse history and argument checks.
            messages = [_muse_history_message(m) for m in req.messages]
            try:
                prompt_ids = await run_tokenizer(
                    muse_chat_prompt,
                    server.tok,
                    messages,
                    tools=tools,
                    reasoning_effort=req.reasoning_effort,
                    chat_template_kwargs=req.chat_template_kwargs,
                )
            except ValueError as exc:
                raise APIError(f"Chat template error: {exc}") from None
        else:
            kwargs = _template_kwargs(req.chat_template_kwargs, req.reasoning_effort)
            messages = normalize_messages(req.messages)
            try:
                prompt_ids = await run_tokenizer(
                    server.tok.apply_chat_template,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except Exception as exc:  # jinja 的 TemplateError 等：vLLM 回 400
                raise APIError(f"Chat template error: {exc}") from None

        param = "max_completion_tokens" if req.max_completion_tokens is not None else "max_tokens"
        requested = (
            req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        )
        defaults = server.cfg.generation_defaults
        max_tokens = resolve_max_tokens(
            requested, len(prompt_ids), server.cfg.max_model_len, param, defaults
        )
        params = build_sampling(req, max_tokens, defaults)
        stop = stop_strings(req)

        parser = None
        if server.cfg.muse:
            # Always parse recipients, even with no tools or public reasoning field.
            parser = MuseOutputParser(tools=tools, keep_tool_calls=tool_choice == "auto")
        elif server.cfg.reasoning_parser or server.cfg.tool_parser:
            thinking = bool(kwargs.get("enable_thinking", True))
            parser = Qwen3OutputParser(
                reasoning=bool(server.cfg.reasoning_parser) and thinking,
                start_in_reasoning=prompt_starts_in_reasoning(prompt_ids, server.special_ids),
                parse_tools=server.cfg.tool_parser is not None and tools is not None,
                keep_tool_calls=tool_choice == "auto",
                tools=tools,
            )
        rid = request_id(request)
        gen = server.start(prompt_ids, params, stop, parser)
        details = bool(server.cfg.reasoning_parser)
        ctx = _ChatCtx(
            f"chatcmpl-{rid}", int(time.time()), server.model_name, server.cfg.fingerprint
        )
        if req.stream:
            opts = req.stream_options
            include_usage = bool(opts and opts.include_usage)
            continuous = include_usage and bool(opts.continuous_usage_stats)
            return _stream_response(
                server,
                rid,
                gen,
                max_tokens,
                _chat_stream(gen, ctx, include_usage, continuous, details),
            )
        return await _with_cancellation(
            request, server, rid, gen, max_tokens, _chat_full(gen, ctx, details)
        )

    # ---- /v1/completions ----

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await read_json(request)
        req: CompletionRequest = parse_request(body, CompletionRequest)
        server.check_model(req.model)
        prompt_ids = await _completion_prompt(server, req, run_tokenizer)
        defaults = server.cfg.generation_defaults
        requested = 16 if req.max_tokens is None else req.max_tokens  # vLLM：null 也當成預設值 16
        max_tokens = resolve_max_tokens(
            requested, len(prompt_ids), server.cfg.max_model_len, "max_tokens", defaults
        )
        params = build_sampling(req, max_tokens, defaults)
        stop = stop_strings(req)
        rid = request_id(request)
        gen = server.start(prompt_ids, params, stop, None)
        ctx = _ChatCtx(f"cmpl-{rid}", int(time.time()), server.model_name, server.cfg.fingerprint)
        if req.stream:
            opts = req.stream_options
            include_usage = bool(opts and opts.include_usage)
            continuous = include_usage and bool(opts.continuous_usage_stats)
            return _stream_response(
                server,
                rid,
                gen,
                max_tokens,
                _completion_stream(gen, ctx, include_usage, continuous),
            )
        return await _with_cancellation(
            request, server, rid, gen, max_tokens, _completion_full(gen, ctx)
        )

    return app


# ---- chat 的組裝 ----


@dataclass
class _ChatCtx:
    id: str
    created: int
    model: str
    fingerprint: str | None


# HF `apply_chat_template` 自己的參數。client 經由 chat_template_kwargs 傳進來會改變 tokenize 的方式
# （截斷、回傳 tensor）或和本引擎傳的參數衝突，所以拿掉。vLLM 先 render 成字串再另外 tokenize，
# 這些參數在 vLLM 也不會生效（它丟掉哪些、留哪些沒有在原始碼裡逐一確認，見 docs/open-questions.md）。
_HF_CONTROL_KWARGS = frozenset(
    {
        "conversation",
        "messages",
        "tools",
        "documents",
        "add_generation_prompt",
        "continue_final_message",
        "tokenize",
        "padding",
        "truncation",
        "max_length",
        "return_tensors",
        "return_dict",
        "return_assistant_tokens_mask",
        "tokenizer_kwargs",
    }
)


def _template_kwargs(user: dict | None, reasoning_effort: str | None) -> dict:
    """chat_template_kwargs 加上頂層的 reasoning_effort。

    vLLM chat_completion/protocol.py:682-703：頂層的值覆蓋 chat_template_kwargs 裡的同名值
    （`merge_kwargs`），`enable_thinking` 只在使用者沒有設時才由 reasoning_effort 推出。
    request 裡帶 chat template 時 vLLM 沒開 --trust-request-chat-template 就拒絕（online_renderer.py:773-791），
    本引擎沒有這個 flag，一律拒絕。
    """
    user = dict(user or {})
    if user.get("chat_template") is not None:
        raise APIError(
            "Chat template is passed with request, but --trust-request-chat-template is not set. "
            "Refused request with untrusted chat template."
        )
    kwargs = {k: v for k, v in user.items() if k not in _HF_CONTROL_KWARGS and k != "chat_template"}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
        if "enable_thinking" not in user:
            kwargs["enable_thinking"] = reasoning_effort != "none"
    return kwargs


def _muse_history_message(message: dict) -> dict:
    if message.get("role") != "assistant":
        return message
    return {
        key: value
        for key, value in message.items()
        if value is not None or key not in ("refusal", "audio", "function_call")
    }


def _normalize_tool_choice(tool_choice, tools):
    """vllm/entrypoints/openai/chat_completion/protocol.py:1008-1086 的正規化；本引擎只支援 auto 與 none（計畫第 11 節），
    required 與指定函式由 gateway 改送 vLLM。"""
    if tools is not None:
        if tool_choice is None:
            tool_choice = "auto"
    elif tool_choice is None or tool_choice == "auto":
        tool_choice = "none"
    if tool_choice in ("auto", "none"):
        return tool_choice
    if tools is None:
        raise APIError("When using `tool_choice`, `tools` must be set.", param="tool_choice")
    desc = '"required"' if tool_choice == "required" else "a named function"
    raise APIError(f"tool_choice={desc} is not supported by this engine; only \"auto\" and \"none\" are supported", param="tool_choice")  # fmt: skip


def _chat_finish_reason(gen: Generation, calls_made: bool) -> str:
    """vllm/entrypoints/serve/utils/tool_calls_utils.py:41-59。"""
    reason = gen.finish_reason or "stop"
    if calls_made and reason == "stop":
        return "tool_calls"
    return reason


async def _chat_full(gen: Generation, ctx: _ChatCtx, details: bool) -> dict:
    content = ""
    async for _r, c, _k, _final in gen.updates():
        content += c
    if gen.finish_reason == "error":
        raise APIError("Internal server error", status=500, err_type="InternalServerError")
    if gen.parser is not None:
        res = gen.parser.result()
        reasoning, content, calls = res.reasoning, res.content, res.tool_calls
    else:
        reasoning, calls = None, []  # 沒有 parser：content 是原文
    message = {
        "role": "assistant",
        "content": content,
        "refusal": None,
        "audio": None,
        "function_call": None,
    }
    if calls:
        message["tool_calls"] = [tool_call_json(c) for c in calls]
    message["reasoning"] = reasoning
    return {
        "id": ctx.id,
        "object": "chat.completion",
        "created": ctx.created,
        "model": ctx.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": _chat_finish_reason(gen, bool(calls)),
                "stop_reason": gen.stop_reason,
                "token_ids": None,
                "routed_experts": None,
                "weight_versions": None,
            }
        ],
        "service_tier": None,
        "system_fingerprint": ctx.fingerprint,
        "usage": gen.usage(details),
        "prompt_logprobs": None,
        "prompt_token_ids": None,
        "prompt_text": None,
        "kv_transfer_params": None,
        "ec_transfer_params": None,
        "metrics": None,
    }


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False, separators=(',', ':'))}\n\n"


async def _chat_stream(
    gen: Generation, ctx: _ChatCtx, include_usage: bool, continuous: bool, details: bool
):
    """vllm/entrypoints/openai/chat_completion/serving.py:497-943 的 chunk 順序：role chunk → delta chunk →
    finish chunk →（include_usage 時）usage chunk → [DONE]。欄位是 exclude_unset 的結果（推測，待 fixture 確認）。"""
    head = {
        "id": ctx.id,
        "object": "chat.completion.chunk",
        "created": ctx.created,
        "model": ctx.model,
    }

    def with_usage(chunk):
        if continuous:
            chunk["usage"] = gen.usage(details)
        return chunk

    yield _sse(
        with_usage(
            {
                **head,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "logprobs": None,
                        "finish_reason": None,
                    }
                ],  # fmt: skip
                "prompt_token_ids": None,
                "prompt_text": None,
            }
        )
    )
    n_calls = 0
    calls_made = False
    async for r, c, calls, final in gen.updates():
        delta: dict = {}
        if r:
            delta["reasoning"] = r
        if c:
            delta["content"] = c
        if calls:
            delta["tool_calls"] = [tool_call_json(k, n_calls + i) for i, k in enumerate(calls)]
            n_calls += len(calls)
            calls_made = True
        if gen.finish_reason == "error":
            yield _sse(error_body("Internal server error", "InternalServerError", 500))
            break
        if not final:
            if delta:
                choice = {
                    "index": 0,
                    "delta": delta,
                    "logprobs": None,
                    "finish_reason": None,
                    "token_ids": None,
                }
                yield _sse(with_usage({**head, "choices": [choice], "kv_transfer_params": None}))
            continue
        choice = {
            "index": 0,
            "delta": delta,
            "logprobs": None,
            "finish_reason": _chat_finish_reason(gen, calls_made),
            "stop_reason": gen.stop_reason,
            "token_ids": None,
            "weight_versions": None,
        }
        chunk = {**head, "choices": [choice], "kv_transfer_params": None}
        if not include_usage:
            chunk["system_fingerprint"] = ctx.fingerprint
        yield _sse(with_usage(chunk))
        if include_usage:
            usage_chunk = {
                **head,
                "choices": [],
                "usage": gen.usage(details),
                "system_fingerprint": ctx.fingerprint,
            }
            if usage_chunk["usage"]["completion_tokens_details"] is None:
                del usage_chunk["usage"]["completion_tokens_details"]
            if ctx.fingerprint is None:
                del usage_chunk["system_fingerprint"]
            yield _sse(usage_chunk)
    yield "data: [DONE]\n\n"


# ---- completions 的組裝 ----


async def _completion_prompt(server: Server, req: CompletionRequest, run_tokenizer) -> list[int]:
    p = req.prompt
    if isinstance(p, list) and len(p) == 1 and isinstance(p[0], (str, list)):
        p = p[0]  # 只有一個 prompt 的 batch 寫法
    if isinstance(p, str):
        if not p:
            raise APIError(
                "Either prompt or prompt_embeds must be provided and non-empty.", param="prompt"
            )
        return await run_tokenizer(server.tok.encode, p, add_special_tokens=req.add_special_tokens)
    if p and all(isinstance(x, int) for x in p):
        return list(p)
    if not p:
        raise APIError(
            "Either prompt or prompt_embeds must be provided and non-empty.", param="prompt"
        )
    raise APIError("Only a single prompt per request is supported by this engine", param="prompt")


async def _completion_full(gen: Generation, ctx: _ChatCtx) -> dict:
    text = ""
    async for _r, c, _k, _final in gen.updates():
        text += c
    if gen.finish_reason == "error":
        raise APIError("Internal server error", status=500, err_type="InternalServerError")
    usage = gen.usage(False)
    return {
        "id": ctx.id,
        "object": "text_completion",
        "created": ctx.created,
        "model": ctx.model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": gen.finish_reason,
                "stop_reason": gen.stop_reason,
                "token_ids": None,
                "prompt_logprobs": None,
                "prompt_token_ids": None,
                "routed_experts": None,
                "weight_versions": None,
            }
        ],
        "service_tier": None,
        "system_fingerprint": ctx.fingerprint,
        "usage": usage,
        "kv_transfer_params": None,
        "ec_transfer_params": None,
        "metrics": None,
    }


async def _completion_stream(gen: Generation, ctx: _ChatCtx, include_usage: bool, continuous: bool):
    """vllm/entrypoints/openai/completion/serving.py：沒有 role chunk；每個 chunk 的 choice 欄位固定。"""
    head = {"id": ctx.id, "object": "text_completion", "created": ctx.created, "model": ctx.model}

    def choice(text, finish=None, stop_reason=None):
        return {
            "index": 0,
            "text": text,
            "logprobs": None,
            "finish_reason": finish,
            "stop_reason": stop_reason,
            "prompt_token_ids": None,
            "token_ids": None,
            "weight_versions": None,
        }

    def with_usage(chunk):
        if continuous:
            chunk["usage"] = gen.usage(False)
            del chunk["usage"]["completion_tokens_details"]
        return chunk

    async for _r, c, _k, final in gen.updates():
        if gen.finish_reason == "error":
            yield _sse(error_body("Internal server error", "InternalServerError", 500))
            break
        if not final:
            if c:
                yield _sse(with_usage({**head, "choices": [choice(c)], "kv_transfer_params": None}))
            continue
        chunk = {
            **head,
            "choices": [choice(c, gen.finish_reason, gen.stop_reason)],
            "kv_transfer_params": None,
        }
        if not include_usage:
            chunk["system_fingerprint"] = ctx.fingerprint
        yield _sse(with_usage(chunk))
        if include_usage:
            usage = gen.usage(False)
            del usage["completion_tokens_details"]
            usage_chunk = {**head, "choices": [], "usage": usage}
            if ctx.fingerprint is not None:
                usage_chunk["system_fingerprint"] = ctx.fingerprint
            yield _sse(usage_chunk)
    yield "data: [DONE]\n\n"


# ---- 取消與收尾 ----


class _GuardedStream(StreamingResponse):
    """不管 response 怎麼結束都呼叫 on_close。

    client 在 generator 開始之前就斷線時，starlette 不會進到 generator，它的 finally 不會執行；
    ASGI spec 2.4 送 header 失敗時連 background task 也不會執行。所以在 `__call__` 外面收尾。
    """

    def __init__(self, content, on_close, **kwargs):
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def _stream_response(server: Server, rid: str, gen: Generation, max_tokens: int, chunks):
    return _GuardedStream(
        _guard(server, rid, gen, max_tokens, chunks),
        on_close=lambda: _finish(server, rid, gen, max_tokens),
        media_type="text/event-stream",
    )


async def _guard(server: Server, rid: str, gen: Generation, max_tokens: int, chunks):
    """串流：client 斷線時 starlette 會取消這個 generator，finally 裡 abort，engine 在下一步之前釋放 cache。

    產生 chunk 時出錯（parser、tool 參數轉型別等）：和 vLLM 一樣送一個 error chunk 再送 [DONE]
    （chat_completion/serving.py:977-983），HTTP 狀態碼已經是 200。
    """
    try:
        try:
            async for chunk in chunks:
                yield chunk
        except Exception as exc:
            log.exception("request %s: error while streaming", rid)
            yield _sse(error_from_exception(exc).body())
            yield "data: [DONE]\n\n"
    finally:
        _finish(server, rid, gen, max_tokens)


async def _with_cancellation(
    request: Request, server: Server, rid: str, gen: Generation, max_tokens: int, work
):
    """非串流：同時等結果與 client 斷線（vLLM 的 `with_cancellation`），斷線就 abort。"""
    task = asyncio.ensure_future(work)
    watcher = asyncio.ensure_future(_wait_disconnect(request))
    try:
        done, _ = await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return JSONResponse(task.result())
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        return Response(status_code=499)  # client 已經斷線，這個 response 不會送到
    finally:
        watcher.cancel()
        if not task.done():
            task.cancel()
        _finish(server, rid, gen, max_tokens)


async def _wait_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


def _finish(server: Server, rid: str, gen: Generation, max_tokens: int) -> None:
    """可以重複呼叫，只有第一次有作用。"""
    if gen.closed:
        return
    gen.closed = True
    if gen.finish_reason is None:  # 還沒結束就離開：client 斷線或出錯
        gen.stream.abort()
        gen.finish_reason = "abort"
    server.finish_log(rid, gen.stream, gen.finish_reason, gen.num_output, max_tokens)
