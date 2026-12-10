"""OpenAI 相容 API 的 request 欄位、驗證、錯誤格式與 sampling 預設值。

錯誤格式、訊息與 status code 照 vLLM v0.35.0（規格與出處見 M3 devlog）：
- body 是 `{"error": {"message", "type", "param", "code"}}`，HTTP status 等於 code。
- pydantic 驗證錯誤回 400，type 是 "Bad Request"，訊息是 "N validation error(s):..."。
- 其他 request 錯誤回 400，type 是 "BadRequestError"，訊息結尾有 "(parameter=..., value=...)"。

和 vLLM 刻意不同的地方（計畫第 9 節）：vLLM 會靜默忽略不認得的欄位；本引擎對不支援的欄位回 400 並指出欄位名稱。
值等於 OpenAI 預設值（例如 n=1、frequency_penalty=0）的欄位不改變結果，所以照常接受。
"""

from __future__ import annotations

import json
import math
import re
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from engine.core.sequence import SamplingParams

MAX_STOP_STRINGS = 4  # vLLM 的 VLLM_MAX_STOP_STRINGS 預設值

# ---- 錯誤 ----


class APIError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int = 400,
        err_type: str = "BadRequestError",
        param: str | None = None,
        value: Any = None,
    ):
        # vllm/exceptions.py:49-56：VLLMValidationError 在訊息後面附上 parameter 與 value
        extras = []
        if param is not None:
            extras.append(f"parameter={param}")
        if value is not None:
            extras.append(f"value={value}")
        if extras and err_type == "BadRequestError":
            message = f"{message} ({', '.join(extras)})"
        super().__init__(message)
        self.message = message
        self.status = status
        self.err_type = err_type
        self.param = param

    def body(self) -> dict:
        return error_body(self.message, self.err_type, self.status, self.param)


def error_body(message: str, err_type: str, code: int, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": err_type, "param": param, "code": code}}


def sanitize_message(message: str) -> str:
    """vllm/entrypoints/serve/exception_handling/utils.py：拿掉記憶體位址、traceback 與檔案路徑。"""
    message = re.sub(r" at 0x[0-9a-fA-F]+>", ">", message)
    message = re.sub(r'\n?\s*File "[^"]+", line \d+, in \S+(\n\s+.*)?', "", message)
    message = re.sub(r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\w.\-]+)+", "<path>", message)
    if "." in message:
        message = re.sub(r"(?>/[\w\-]+)+/[\w\-]+\.\w+", "<path>", message)
    return message.strip()


def error_from_exception(exc: BaseException) -> APIError:
    """沒有轉成 APIError 的例外怎麼回（vllm/entrypoints/serve/exception_handling/error_response.py:14-104
    裡非 VLLMError 的分支）。"""
    if isinstance(exc, APIError):
        return exc
    msg = sanitize_message(str(exc))
    if isinstance(exc, (ValueError, TypeError, OverflowError)) or any(
        c.__name__ == "TemplateError" for c in type(exc).__mro__
    ):
        return APIError(msg)
    if isinstance(exc, NotImplementedError):
        return APIError(msg, status=501, err_type="NotImplementedError")
    return APIError(msg, status=500, err_type="InternalServerError")


def overloaded_error() -> APIError:
    # vllm/exceptions.py QueueOverflowError
    return APIError(
        "The engine is currently busy and cannot accept new requests. "
        "Please try again later or on a different instance.",
        status=503,
        err_type=HTTPStatus.SERVICE_UNAVAILABLE.phrase,
    )


def validation_error(exc: ValidationError) -> APIError:
    """vllm/entrypoints/serve/exception_handling/handlers/validation.py:149-195 的格式。"""
    errs = exc.errors(include_url=False)
    label = "error" if len(errs) == 1 else "errors"
    msg = f"{len(errs)} validation {label}:\n"
    for e in errs[:10]:
        loc = ".".join(str(x) for x in ("body", *e["loc"]))
        inp = repr(e.get("input"))
        if len(inp) > 200:
            inp = inp[:200] + "...[truncated]"
        msg += f"  {{'type': '{e['type']}', 'loc': '{loc}', 'msg': '{e['msg']}', 'input': {inp}}}\n"
    if len(errs) > 10:
        msg += f"  ...and {len(errs) - 10} more errors\n"
    param = ".".join(str(x) for x in ("body", *errs[0]["loc"])) if errs else None
    return APIError(msg, err_type=HTTPStatus.BAD_REQUEST.phrase, param=param)


def json_body_error(detail: str) -> APIError:
    return APIError(
        f"1 validation error:\n  {{'type': 'json_invalid', 'loc': 'body', 'msg': '{detail}'}}\n",
        err_type=HTTPStatus.BAD_REQUEST.phrase,
        param="body",
    )


# ---- 不支援的欄位 ----

# 不支援、但送 OpenAI 預設值不會改變結果的欄位（None 一律接受）
_NOOP_VALUES: dict[str, tuple] = {
    "n": (1,),
    "frequency_penalty": (0, 0.0),
    "logprobs": (False, 0),
    "top_logprobs": (0,),
    "logit_bias": ({},),
    "parallel_tool_calls": (True,),
    "echo": (False,),
    "best_of": (1,),
    "include_reasoning": (True,),
    "skip_special_tokens": (True,),
    "include_stop_str_in_output": (False,),
    "add_generation_prompt": (True,),
    "continue_final_message": (False,),
    "stop_token_ids": ([],),
    "response_format": ({"type": "text"},),
    "min_tokens": (0,),
    "suffix": ("",),
}
# 只是描述性的欄位，不影響輸出
_METADATA_FIELDS = {"user", "metadata", "store", "service_tier"}


def check_unsupported(body: dict, model: type[BaseModel]) -> None:
    for key, value in body.items():
        if key in model.model_fields or key in _METADATA_FIELDS:
            continue
        noop = _NOOP_VALUES.get(key, ())
        if key == "logprobs" and "prompt" in model.model_fields:
            noop = ()  # /v1/completions 的 logprobs 是整數，0 表示要回傳取樣 token 的 logprob
        if value is None or value in noop:
            continue
        raise APIError(
            f"Unsupported parameter: '{key}' is not supported by this engine",
            param=key,
        )


# ---- request ----


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")  # 不支援的欄位已經在 check_unsupported 擋掉


class StreamOptions(_Base):
    include_usage: bool | None = False
    continuous_usage_stats: bool | None = False


class _SamplingFields(_Base):
    model: str | None = None
    stream: bool | None = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    seed: int | None = Field(default=None, ge=-(2**63), le=2**63 - 1)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    ignore_eos: bool = False  # vLLM 擴充欄位；bench 用（docs/open-questions.md）


class FunctionDefinition(BaseModel):
    # vllm/entrypoints/generate/base/protocol.py:314-319；其他欄位原樣傳給 chat template
    model_config = ConfigDict(extra="allow")
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolParam(BaseModel):
    # vllm/entrypoints/openai/chat_completion/protocol.py:233-236
    model_config = ConfigDict(extra="allow")
    type: Literal["function"] = "function"
    function: FunctionDefinition


class ChatCompletionRequest(_SamplingFields):
    messages: list[dict[str, Any]]
    tools: list[ToolParam] | None = None
    tool_choice: Literal["none", "auto", "required"] | dict[str, Any] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None


class CompletionRequest(_SamplingFields):
    prompt: str | list[int] | list[str] | list[list[int]]
    max_tokens: int | None = 16
    add_special_tokens: bool = True


def parse_request(body: Any, model: type[BaseModel]):
    if not isinstance(body, dict):
        raise json_body_error("Input should be a valid dictionary")
    check_unsupported(body, model)
    try:
        req = model.model_validate(body)
    except ValidationError as exc:
        raise validation_error(exc) from None
    if req.stream_options is not None and not req.stream:
        raise APIError(
            "Stream options can only be defined when `stream=True`.", param="stream_options"
        )
    return req


# ---- sampling ----

# OpenAI 預設值（vllm/entrypoints/openai/chat_completion/protocol.py:736-744）
_OPENAI_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
_GEN_CONFIG_KEYS = (*_OPENAI_DEFAULTS, "max_new_tokens")


def load_generation_defaults(model_dir: str | Path) -> dict:
    """vLLM `--generation-config auto`：從 generation_config.json 讀 sampling 預設值（vllm/config/model.py:2074-2165）。
    檔案不存在時沒有預設值，用 OpenAI 預設值（Qwen3.5-0.8B 就沒有這個檔案）。"""
    path = Path(model_dir).expanduser() / "generation_config.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {k: raw[k] for k in _GEN_CONFIG_KEYS if raw.get(k) is not None}


def resolve_max_tokens(
    requested: int | None, prompt_len: int, max_model_len: int, param: str, defaults: dict
) -> int:
    """vLLM 的長度處理（vllm/renderers/params.py、vllm/entrypoints/serve/utils/api_utils.py:234-270）：
    prompt 太長或 max_tokens 本身超過 max_model_len 回 400；prompt + max_tokens 超過時默默縮小 max_tokens。"""
    if prompt_len > max_model_len:
        raise APIError(
            f"This model's maximum context length is {max_model_len} tokens. However, your prompt contains "
            f"{prompt_len} input tokens, which exceeds this limit even without any output tokens. "
            "Please reduce the length of the input prompt.",
            param="input_tokens",
        )
    if requested is not None and requested > max_model_len:
        raise APIError(
            f"{param}={requested} cannot be greater than max_model_len={max_model_len}. "
            "Please request fewer output tokens.",
            param=param,
        )
    room = max_model_len - prompt_len
    candidates = [room, requested, defaults.get("max_new_tokens") if requested is None else None]
    value = min(v for v in candidates if v is not None)
    if value < 1:
        raise APIError(
            f"max_tokens must be at least 1, got {value}.", param="max_tokens", value=value
        )
    return value


def build_sampling(req: _SamplingFields, max_tokens: int, defaults: dict) -> SamplingParams:
    """request 的值 → generation_config 的預設值 → OpenAI 預設值（chat_completion/protocol.py:779-854），
    再照 vLLM `SamplingParams._verify_args` 的規則檢查（vllm/sampling_params.py:669-782）。"""

    def pick(name):
        v = getattr(req, name)
        if v is None:
            v = defaults.get(name, _OPENAI_DEFAULTS[name])
        return v

    temperature = float(pick("temperature"))
    top_p = float(pick("top_p"))
    top_k = int(pick("top_k"))
    min_p = float(pick("min_p"))
    presence = float(pick("presence_penalty"))
    repetition = float(pick("repetition_penalty"))

    if not -2.0 <= presence <= 2.0:
        raise APIError(f"presence_penalty must be in [-2, 2], got {presence}.")
    if not math.isfinite(repetition):
        raise APIError(f"repetition_penalty must be a finite number, got {repetition}.")
    if repetition <= 0.0:
        raise APIError(f"repetition_penalty must be greater than zero, got {repetition}.")
    if not math.isfinite(temperature):
        raise APIError(
            f"temperature must be a finite number, got {temperature}.",
            param="temperature",
            value=temperature,
        )
    if temperature < 0.0:
        raise APIError(
            f"temperature must be non-negative, got {temperature}.",
            param="temperature",
            value=temperature,
        )
    if temperature > 2.0:
        raise APIError(
            f"temperature must be in [0, 2], got {temperature}.",
            param="temperature",
            value=temperature,
        )
    if not 0.0 < top_p <= 1.0:
        raise APIError(f"top_p must be in (0, 1], got {top_p}.", param="top_p", value=top_p)
    if top_k < -1:
        raise APIError(f"top_k must be 0 (disable), or at least 1, got {top_k}.")
    if not 0.0 <= min_p <= 1.0:
        raise APIError(f"min_p must be in [0, 1], got {min_p}.")
    if top_k == -1:
        top_k = 0  # vLLM 把 -1 當成關閉
    seed = req.seed
    if seed == -1:
        seed = None
    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence,
        repetition_penalty=repetition,
        seed=seed,
        max_tokens=max_tokens,
        ignore_eos=req.ignore_eos,
    )


def stop_strings(req: _SamplingFields) -> list[str]:
    stop = req.stop
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if len(stop) > MAX_STOP_STRINGS:
        raise APIError(
            f"stop can contain at most {MAX_STOP_STRINGS} strings, got {len(stop)}.", param="stop"
        )
    if any(s == "" for s in stop):
        raise APIError("stop cannot contain an empty string.")
    return list(dict.fromkeys(stop))  # vLLM 去掉重複
