"""M4-E dynamic workload and acceptance checks, including forced recomputation."""

import asyncio
from pathlib import Path

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.loader.safetensors import load_qwen3_8
from tools.common.config import load_config, model_config
from tools.dynamic_graphs import Arrival, p95, traffic, trial, verify


@pytest.mark.parametrize("profile", ["burst", "paced"])
def test_workload(profile):
    names = [str(i) for i in range(18)]
    jobs = traffic(names, profile)
    assert jobs[0].ms == 0 and [j.ms for j in jobs] == sorted(j.ms for j in jobs)
    assert [j.name for j in jobs if not j.cancel_at] == names
    assert sum(j.length for j in jobs if not j.cancel_at) == 204
    assert [j.cancel_at for j in jobs if j.cancel_at] == [2, 3]
    assert sum(j.length for j in traffic(names, profile, True) if not j.cancel_at) == 1152
    assert p95(list(reversed(range(1, 21)))) == 19


@pytest.mark.parametrize(
    ("cancel_at", "ids", "reason"),
    [
        (None, [1, 2], "length"),
        (None, [1, 2, 3], "abort"),
        (1, [1, 9], "abort"),
        (2, [1], "abort"),
        (1, [1, 2, 3], "length"),
    ],
)
def test_reject_bad_streams(cancel_at, ids, reason):
    with pytest.raises(RuntimeError, match="sample"):
        verify(Arrival("sample", 0, 3, cancel_at), ids, reason, [1, 2, 3])


def test_abort_can_finish_inflight_step():
    verify(Arrival("sample", 0, 3, 1), [1, 2], "abort", [1, 2, 3])


@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_recompute_and_reuse(tiny_qwen3_8, cuda, monkeypatch):
    if cuda and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)):
        pytest.skip("requires sm89")
    path = tiny_qwen3_8
    if cuda:
        cfg = load_config("configs/proxy.qwen3_5_0_8b.toml")
        path = model_config(cfg, "qwen3_5_0_8b")["path"]
        if not Path(path).is_dir():
            pytest.skip("requires local Qwen3.5-0.8B")
    model, _ = load_qwen3_8(
        path,
        torch.bfloat16 if cuda else torch.float32,
        "cuda" if cuda else "cpu",
        request_local=True,
        hf_conv=cuda,
        decode_graphs=(2, 8) if cuda else (),
    )
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=16,
            block_size=4,
            scheduler=SchedulerConfig(max_num_seqs=8, max_model_len=32),
        ),
    )
    prompts = {str(i): [i + 1] * 7 for i in range(8)}
    truth = {k: greedy(model, p, 8, stop_at_eos=False) for k, p in prompts.items()}
    jobs = [Arrival(k, 0, 8) for k in prompts]
    # The last sequence diverged at token 3 on sm89 when its two previous
    # outputs were batched with the prompt in a single forward after preemption.
    forward = model.forward
    prefill_lengths = []

    def observe(batch, cache):
        if batch.is_prefill:
            prefill_lengths.extend(batch.cu_seqlens.diff().tolist())
        return forward(batch, cache)

    monkeypatch.setattr(model, "forward", observe)
    graphs = model.decode_graphs
    for i, mode in enumerate((None, graphs, graphs)):
        model.decode_graphs = mode
        prefill_lengths.clear()
        result = asyncio.run(asyncio.wait_for(trial(engine, jobs, prompts, truth), timeout=60))
        assert result["preemptions"] == 4
        assert prefill_lengths == [7] * 12
        assert result["decode"][8] == 1
        assert len(result["requests"]) == 8
        if mode is not None:
            assert result["replays"] > 0
            assert (8 in result["captures"]) == (i == 1)
        else:
            assert result["replays"] == 0
        engine.cache.check_idle()


def test_timed_http_streams(tiny_qwen3_8):
    from engine.frontend.tokenizer import Tokenizer

    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    engine = LLMEngine(
        model,
        EngineConfig(num_kv_blocks=8, scheduler=SchedulerConfig(max_num_seqs=2, max_model_len=32)),
    )
    prompts = {"early": [1, 2, 3], "late": [4, 5]}
    truth = {k: greedy(model, p, 4, stop_at_eos=False) for k, p in prompts.items()}
    jobs = [Arrival("early", 0, 4), Arrival("late", 5, 2), Arrival("early", 6, 4)]
    result = asyncio.run(trial(engine, jobs, prompts, truth, Tokenizer(tiny_qwen3_8)))
    assert [r["tokens"] for r in result["requests"]] == [4, 2, 4]
    assert 0 < result["ttft_p95_ms"] <= result["latency_p95_ms"]
    assert result["useful_tps"] == 10 / result["seconds"]
