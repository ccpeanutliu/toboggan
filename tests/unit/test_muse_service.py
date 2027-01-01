"""K harness tests. Mock only hardware boundaries or response faults, never claim A100 results."""

from unittest.mock import Mock

import httpx
import pytest
import torch
from fastapi.testclient import TestClient as ASGIClient

from engine.frontend.tokenizer import Tokenizer
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from engine.server.app import build_app
from tests.server.test_api_parsers import scripted_client
from tests.support.tiny import build_tiny_muse
from tools.verify_muse import service


@pytest.mark.parametrize("mode", ["pass", "capacity", "mismatch"])
def test_batch_runs_in_order_and_preserves_first_failure(tmp_path, monkeypatch, mode):
    model, inputs = object(), object()
    monkeypatch.setattr(service, "_model", lambda root: model)
    monkeypatch.setattr(service, "muse_cases", lambda root: inputs)
    levels = []

    def run(m, prompts, *, concurrency):
        assert m is model and prompts is inputs
        levels.append(concurrency)
        if concurrency == 4 and mode == "capacity":
            raise torch.cuda.OutOfMemoryError("fixture")
        return {"passed": not (concurrency == 4 and mode == "mismatch")}

    monkeypatch.setattr(service, "run_batch", run)
    report = service.batch(tmp_path, tmp_path)
    assert report["passed"] == (mode == "pass")
    assert levels == ([2, 4, 8] if mode == "pass" else [2, 4])
    assert list(report["levels"]) == list(map(str, levels))
    if mode != "pass":
        assert report["failed_concurrency"] == 4
        assert not report["levels"]["4"]["passed"]


def test_actual_tiny_engine_serves_the_boundary_and_returns_pages(
    tmp_path, tiny_qwen3_8, monkeypatch
):
    build_tiny_muse().save_pretrained(tmp_path)
    model = MuseForCausalLM(load_muse(tmp_path))
    # Same native scheduler and page size. Keep the CPU workload small.
    monkeypatch.setattr(service, "_CONTEXT", 32)
    server = service._server(model, Tokenizer(tiny_qwen3_8), {})
    with ASGIClient(build_app(server)) as client:
        assert service._boundary(client, [1, 27])["passed"]
        pair = service._pair(
            client,
            service._TEXT,
            {
                "model": service._NAME,
                "temperature": 0,
                "max_tokens": 8,
                "ignore_eos": True,
                "prompt": [1, 27],
            },
            2,
        )
        assert pair["passed"] and pair["usage"]["total_tokens"] == 10
    server.engine.engine.cache.check_idle()


@pytest.mark.parametrize("visible", [True, False])
def test_public_chat_must_be_nonempty_and_same_in_both_modes(tiny_qwen3_8, visible):
    tok = Tokenizer(tiny_qwen3_8)
    tok.hf.chat_template = "{{ 'z' }}"
    text = " to=self<|message|>private-data"
    if visible:
        text += "<|eom|><|start|>assistant to=user<|message|>你好"
    client, _ = scripted_client(
        tok,
        "fixture",
        text,
        served_names=[service._NAME],
        muse=True,
        reasoning_parser=None,
        tool_parser="muse",
    )
    with client:
        report = service._pair(
            client,
            service._CHAT,
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 512},
            1,
        )
    assert report["passed"] is visible
    assert "private-data" not in str(report)
    assert report["public_sha256"] == report["stream_sha256"]


def test_incomplete_event_stream_cannot_pass():
    client = Mock()
    client.post.side_effect = [
        httpx.Response(200, json={}),
        httpx.Response(200, headers={"content-type": "text/event-stream"}, text="data: {}\n\n"),
    ]
    assert not service._pair(client, service._TEXT, {}, 2)["passed"]
