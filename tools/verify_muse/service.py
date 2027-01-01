"""A100 Muse BF16 acceptance after snapshot verification, one subprocess per stage.

Exercise the native server stack in-process over ASGI. This measures request
correctness only. It does not sample transport latency or compare with vLLM.
"""

import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.frontend.tokenizer import Tokenizer
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from engine.server.app import Server, ServerConfig, build_app
from engine.server.async_engine import AsyncEngine
from engine.server.protocol import load_generation_defaults
from tools.common.version import sha256_text
from tools.golden.muse_prompts import muse_cases, muse_prompts, template_kwargs
from tools.muse_batch import run_batch

_NAME = "Muse-Glimmer-1.5-30B"
_CONTEXT = 8192
_CHAT = "/v1/chat/completions"
_TEXT = "/v1/completions"


def _model(root: Path):
    model = MuseForCausalLM(load_muse(root, dtype=torch.bfloat16, device="cuda"))
    if model.cfg.vocab_size != 202048 or model.cfg.num_hidden_layers != 52:
        raise ValueError("expected the verified Muse Glimmer 1.5 30B snapshot")
    return model


def batch(model_dir: Path, work: Path) -> dict:
    """Stop at the first unsupported level and preserve every earlier result."""
    prompts = muse_cases(model_dir)
    model = _model(model_dir)
    levels = {}
    for size in (2, 4, 8):
        try:
            report = run_batch(model, prompts, concurrency=size)
        except torch.cuda.OutOfMemoryError:
            report = {"passed": False, "error": "OutOfMemoryError"}
        levels[str(size)] = report
        if not report["passed"]:
            return {"passed": False, "failed_concurrency": size, "levels": levels}
    return {"passed": True, "levels": levels}


def _server(model, tok, defaults) -> Server:
    config = EngineConfig(
        num_kv_blocks=_CONTEXT // 16,
        block_size=16,
        scheduler=SchedulerConfig(max_num_seqs=1, max_model_len=_CONTEXT),
        eos_token_ids=model.eos_token_ids,
    )
    return Server(
        ServerConfig(
            served_names=[_NAME],
            model_root=_NAME,
            max_model_len=_CONTEXT,
            muse=True,
            tool_parser="muse",
            generation_defaults=defaults,
        ),
        AsyncEngine(LLMEngine(model, config)),
        tok,
    )


def _usage(body):
    return {
        key: body["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def _pair(client, path: str, body: dict, length: int) -> dict:
    """Same deterministic prompt twice. Retain only hashes of public output."""
    reply = client.post(path, json=body)
    stream = client.post(
        path, json={**body, "stream": True, "stream_options": {"include_usage": True}}
    )
    report = {"passed": False, "status": reply.status_code, "stream_status": stream.status_code}
    if (
        reply.status_code != 200
        or stream.status_code != 200
        or not stream.headers.get("content-type", "").startswith("text/event-stream")
    ):
        return report
    lines = [line for line in stream.iter_lines() if line]
    if (
        len(lines) < 3
        or lines[-1] != "data: [DONE]"
        or not all(line.startswith("data: ") for line in lines)
    ):
        return report
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    result = reply.json()
    if chunks[-1].get("choices") != [] or any("error" in frame for frame in chunks):
        return report
    [choice] = result["choices"]
    frames = [f["choices"][0] for f in chunks[:-1]]
    if path == _CHAT:
        messages = [choice["message"], *(c["delta"] for c in frames)]
        if any(
            m.get("reasoning") or m.get("reasoning_content") or m.get("tool_calls")
            for m in messages
        ):
            return report
        text = messages[0].get("content") or ""
        streamed = "".join(m.get("content", "") for m in messages[1:])
    else:
        text = choice["text"]
        streamed = "".join(c["text"] for c in frames)
    usage = _usage(result)
    generated = usage["completion_tokens"]
    finish = choice["finish_reason"]
    passed = (
        result["model"] == _NAME
        and all(frame["model"] == _NAME for frame in chunks)
        and all(frame["id"] == chunks[0]["id"] for frame in chunks)
        and bool(text.strip())
        and text == streamed
        and finish in ("stop", "length")
        and frames[-1]["finish_reason"] == finish
        and _usage(chunks[-1]) == usage
        and usage["prompt_tokens"] == length
        and 0 < generated <= body["max_tokens"]
        and usage["total_tokens"] == length + generated
        and (not body.get("ignore_eos") or generated == body["max_tokens"])
    )
    return {
        **report,
        "passed": passed,
        "usage": usage,
        "stream_usage": _usage(chunks[-1]),
        "finish_reason": finish,
        "chunks": len(frames),
        "public_sha256": sha256_text(text),
        "stream_sha256": sha256_text(streamed),
    }


def _boundary(client, hello: list[int]) -> dict:
    # One BOS, then a deterministic repeated ordinary token. Leave exactly one slot.
    ids = [hello[0]] + [hello[-1]] * (_CONTEXT - 2)
    body = {"model": _NAME, "prompt": ids, "temperature": 0, "max_tokens": 1, "ignore_eos": True}
    ok = client.post(_TEXT, json=body)
    overflow = client.post(_TEXT, json={**body, "prompt": ids + [hello[-1]]})
    usage = _usage(ok.json()) if ok.status_code == 200 else None
    passed = (
        usage == {"prompt_tokens": _CONTEXT - 1, "completion_tokens": 1, "total_tokens": _CONTEXT}
        and ok.json()["choices"][0]["finish_reason"] == "length"
        and overflow.status_code == 400
        and overflow.json()["error"]["param"] == "max_tokens"
    )
    return {
        "passed": passed,
        "status": ok.status_code,
        "overflow_status": overflow.status_code,
        "usage": usage,
    }


def http(model_dir: Path, work: Path) -> dict:
    """Use the pinned tokenizer, actual model and real request scheduler, with no network."""
    prompts = muse_cases(model_dir)
    server = _server(_model(model_dir), Tokenizer(model_dir), load_generation_defaults(model_dir))
    cases = {}
    tasks = {p.id: p for p in muse_prompts()}
    with TestClient(build_app(server)) as client:
        health = client.get("/health")
        models = client.get("/v1/models")
        cards = models.json().get("data", [])
        ready = (
            health.status_code == 200
            and models.status_code == 200
            and len(cards) == 1
            and cards[0]["id"] == _NAME
            and cards[0]["max_model_len"] == _CONTEXT
        )
        cases["ready"] = {
            "passed": ready,
            "health": health.status_code,
            "models": models.status_code,
        }
        if ready:
            common = {"temperature": 0, "model": _NAME}
            chat = {
                **common,
                "messages": tasks["chat_zh"].messages,
                "chat_template_kwargs": template_kwargs("chat_zh"),
                "max_tokens": 512,
            }
            raw = {
                **common,
                "prompt": tasks["raw_one_word"].text,
                "max_tokens": 8,
                "ignore_eos": True,
            }
            cases["chat_zh"] = _pair(client, _CHAT, chat, len(prompts["chat_zh"]))
            cases["raw_one_word"] = _pair(client, _TEXT, raw, len(prompts["raw_one_word"]))
            cases["context"] = _boundary(client, prompts["raw_one_word"])
            cases["idle"] = {
                "passed": server.engine.num_unfinished() == 0
                and client.get("/health").status_code == 200
            }
    server.engine.engine.cache.check_idle()
    return {"passed": len(cases) == 5 and all(c["passed"] for c in cases.values()), "cases": cases}
