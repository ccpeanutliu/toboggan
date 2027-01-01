"""M6-E: authenticated real-engine HTTP hits, no client-controlled sharing scope."""

import logging

import torch
import uvicorn
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from engine.server import __main__ as cli
from engine.server import app
from tests.server.test_api import sse

KEY = "prefix-test-secret"
AUTH = {"Authorization": "Bearer " + KEY}
PATH = "/v1/completions"
BODY = {
    "prompt": [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 4, 5, 6, 8],
    "temperature": 0,
    "max_tokens": 3,
    "ignore_eos": True,
}


def _metrics(client, headers):
    response = client.get("/metrics", headers=headers)
    assert response.status_code == 200
    assert KEY not in response.text and "private-id" not in response.text
    metrics = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if "prefix_cache" in sample.name and not sample.name.endswith("_created"):
                assert sample.labels == {"engine": "0", "model_name": "tiny"}
                metrics[sample.name] = sample.value
    return metrics


def test_authenticated_prefix_cache_across_streaming_and_full(
    monkeypatch, caplog, tiny_qwen3_8, tiny_model
):
    caplog.set_level(logging.INFO, logger="engine.server")
    monkeypatch.setenv("TOBOGGAN_API_KEY", KEY)
    monkeypatch.delenv("TOBOGGAN_PROFILE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spec = tiny_model.cache_spec
    monkeypatch.setattr(
        cli, "CPU_KV_BYTES", 2 * spec.state_bytes_per_seq + 32 * 8 * spec.kv_bytes_per_token
    )
    servers = []
    build = app.build_app

    def capture(server, **kw):
        servers.append(server)
        return build(server, **kw)

    monkeypatch.setattr(app, "build_app", capture)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: apps.append(application))
    cli.main(
        [
            "--model",
            str(tiny_qwen3_8),
            "--served-model-name",
            "tiny",
            "--max-model-len",
            "128",
            "--max-num-seqs",
            "2",
            "--block-size",
            "8",
            "--prefix-entries",
            "2",
            "--prefix-interval",
            "8",
            "--enable-prefix-caching",
        ]
    )
    engine = servers[0].engine.engine
    assert engine.config.num_kv_blocks == 32 and engine.config.scheduler.chunked_prefill
    assert engine.config.scheduler.max_num_batched_tokens == 8
    with TestClient(apps[0]) as client:
        baseline = _metrics(client, AUTH)
        assert baseline["llm_engine:prefix_cache_max_entries"] == 2
        assert baseline["llm_engine:prefix_cache_interval_tokens"] == 8
        assert client.post(PATH, json=BODY).status_code == 401
        assert client.get("/metrics").status_code == 401
        assert (
            client.post(PATH, headers=AUTH, json=BODY | {"prefix_scope": "private-id"}).status_code
            == 400
        )
        assert _metrics(client, AUTH) == baseline
        cold = client.post(PATH, headers=AUTH, json=BODY | {"user": "private-id"}).json()
        assert cold["usage"]["prompt_tokens"] == 17
        before = _metrics(client, AUTH)
        assert before["vllm:prefix_cache_queries_total"] == 17
        assert before["vllm:prefix_cache_hits_total"] == 0
        assert before["llm_engine:prefix_cache_saves_total"] == 2
        assert before["llm_engine:prefix_cache_entries"] == 2
        assert before["llm_engine:prefix_cache_state_bytes"] == 2 * spec.state_bytes_per_seq
        snap = servers[0].engine.stats()
        response = client.post(
            PATH,
            headers=AUTH,
            json=BODY
            | {
                "stream": True,
                "stream_options": {"include_usage": True},
                "user": "other-private-id",
            },
        )
        assert response.status_code == 200
        events = sse(response)
        assert events[-1] == "[DONE]"
        assert (
            "".join(c["text"] for e in events[:-1] for c in e["choices"])
            == cold["choices"][0]["text"]
        )
        assert events[-2]["usage"]["prompt_tokens"] == 17
        after = _metrics(client, AUTH)
        assert after == _metrics(client, AUTH)
        assert snap.prefix.hits == 0
        assert after["llm_engine:prefix_cache_lookups_total"] == 2
        assert after["llm_engine:prefix_cache_requests_hit_total"] == 1
        assert after["llm_engine:prefix_cache_save_seconds_total"] > 0
        assert after["llm_engine:prefix_cache_restore_seconds_total"] > 0
        assert after["vllm:prefix_cache_queries_total"] == 34
        assert after["vllm:prefix_cache_hits_total"] == 16
        assert client.post(PATH, headers=AUTH, json=BODY | {"prompt": [12] * 17}).status_code == 200
        end = _metrics(client, AUTH)
        assert end["llm_engine:prefix_cache_evictions_total"] == 2
        assert end["vllm:prefix_cache_hits_total"] == 16
        assert client.post(PATH, json=BODY).status_code == 401
        assert _metrics(client, AUTH) == end
    assert "prefix_hit_tokens=16" in caplog.text and "prefix_hit_tokens=0" in caplog.text
    assert KEY not in caplog.text and "private-id" not in caplog.text
    engine.cache.prefix.clear()
    engine.cache.check_idle()


def test_disabled_prefix_counters_stay_zero(client):
    for _ in range(2):
        assert client.post(PATH, json=BODY).status_code == 200
    metrics = _metrics(client, {})
    assert "vllm:prefix_cache_hits_total" in metrics
    assert not any(metrics.values())
