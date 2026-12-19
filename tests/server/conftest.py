from __future__ import annotations

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.frontend.tokenizer import Tokenizer
from engine.loader.safetensors import load_qwen3_8
from engine.server.app import Server, ServerConfig, build_app
from engine.server.async_engine import AsyncEngine

MAX_MODEL_LEN = 256


@pytest.fixture(scope="session")
def tiny_model(tiny_qwen3_8):
    m, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    return m


@pytest.fixture(scope="session")
def tiny_tok(tiny_qwen3_8):
    return Tokenizer(tiny_qwen3_8)


def make_server(
    model, tok, path, max_queued=64, max_model_len=MAX_MODEL_LEN, *, engine_seed=None, **cfg
) -> Server:
    eng = LLMEngine(
        model,
        EngineConfig(
            seed=engine_seed,
            num_kv_blocks=256,
            block_size=8,
            scheduler=SchedulerConfig(
                max_num_seqs=4, max_num_batched_tokens=2048, max_model_len=max_model_len
            ),
            eos_token_ids=(tok.eos_token_id,),
        ),
    )
    config = dict(
        served_names=["tiny", "tiny-alias"],
        model_root=str(path),
        max_model_len=max_model_len,
        fingerprint="llm-engine-test",
    )
    config.update(cfg)
    return Server(ServerConfig(**config), AsyncEngine(eng, max_queued=max_queued), tok)


@pytest.fixture
def server_factory(tiny_model, tiny_tok, tiny_qwen3_8):
    def make(**kw):
        return make_server(tiny_model, tiny_tok, tiny_qwen3_8, **kw)

    return make


@pytest.fixture
def client(server_factory):
    from fastapi.testclient import TestClient

    server = server_factory()
    with TestClient(build_app(server)) as c:
        c.server = server
        yield c
    server.engine.engine.cache.check_idle()
