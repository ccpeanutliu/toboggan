"""M4-F tests use real GDN and attention layers with eager CPU execution."""

from types import SimpleNamespace

import pytest
import torch

from engine.cache.view import GdnState
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from engine.models.decode_graphs import DecodeGraphs, _states
from tools.graph_budget import EagerCheck, frontier, state_bytes, summarize, workload


def test_share_requires_explicit_opt_in(tiny_qwen3_8):
    assert not DecodeGraphs((2, 8)).shared_state
    with pytest.raises(ValueError, match="decode_graphs"):
        load_qwen3_8(tiny_qwen3_8, torch.float32, share_graph_state=True)


def test_scratch_key_separates_slots_layers_and_layouts():
    scratch = {}

    def allocate(idx, length=3, dtype=torch.float32):
        layers = [SimpleNamespace(layer_idx=i) for i in (idx, idx + 1)]
        cache = SimpleNamespace(
            gdn_state=lambda *_: GdnState(torch.ones(2), torch.ones(length, dtype=dtype))
        )
        return _states(layers, 2, cache, scratch)

    a, b = allocate(0), allocate(4)
    assert len({id(s) for s in a.values()}) == 4
    for (layer, i), s in a.items():
        assert s is b[layer + 4, i]
    assert allocate(6, 4)[6, 0] is not a[0, 0]
    assert allocate(6, dtype=torch.bfloat16)[6, 0] is not a[0, 0]


def test_shared_scratch_preserves_each_step_and_slot_reuse(tiny_qwen3_8):
    config = EngineConfig(
        num_kv_blocks=40, block_size=4, scheduler=SchedulerConfig(max_num_seqs=4, max_model_len=64)
    )
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)
    engines = [LLMEngine(model, config) for _ in range(3)]
    modes = [None, EagerCheck((2, 4)), EagerCheck((2, 4), shared_state=True)]

    def add(i, n):
        params = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
        return [e.add_request([i] * (i % 5 + 1), params) for e in engines]

    groups = [add(1, 7), add(2, 8), add(3, 3), add(4, 5)]
    while engines[0].has_unfinished():
        for e, m in zip(engines, modes, strict=True):
            model.decode_graphs = m
            e.step()
        for group in groups:
            for other in group[1:]:
                assert group[0].error is other.error is None
                assert other.output_ids == group[0].output_ids
                assert other.finish_reason == group[0].finish_reason
        for field in ("conv", "recurrent", "k", "v"):
            base = getattr(engines[0].cache, field)
            for e in engines[1:]:
                check = getattr(e.cache, field)
                assert all(torch.equal(v, check[k]) for k, v in base.items())
        if engines[0].num_steps == 2:
            for e, seq in zip(engines, groups[3], strict=True):
                e.abort(seq)
            groups.append(add(9, 4))
    for e in engines:
        e.cache.check_idle()
    assert set(modes[2].plans) == {2, 4}
    # Tiny model contains two groups, each with three GDN layers.
    assert state_bytes(modes[1]) == 6 * model.cache_spec.state_bytes_per_seq
    assert state_bytes(modes[2]) * 2 == state_bytes(modes[1])


def test_identical_requests_under_different_arrival_patterns():
    names = [str(i) for i in range(18)]
    burst = workload(names, "burst")
    paced = workload(names, "paced")
    assert burst == workload(names, "burst")
    assert sorted(j.name for j in paced) == sorted(names)
    assert [(j.name, j.length) for j in burst] == [(j.name, j.length) for j in paced]
    assert sum(j.length for j in burst) == 156
    assert burst[-1].ms < paced[-1].ms
    assert all(a.ms < b.ms for a, b in zip(paced[:-1], paced[1:], strict=True))


def test_budget_counts_resident_storage_even_after_warmup():
    checks = {"shared": dict(matched=18, tokens=1152, resident_bytes=100)}
    runs = {
        "shared": [
            dict(
                seconds=s,
                ttft_p95_ms=2,
                latency_p95_ms=3,
                useful_tps=10,
                replays=1,
                decode={1: 2, 2: 1},
                captures=[],
                net_bytes=0,
                peak_extra_bytes=s,
            )
            for s in (3, 4, 7, 2)
        ]
    }
    row = summarize(runs, checks)["shared"]
    assert row["seconds"] == 3.5 and row["peak_above_base_bytes"] == 107
    assert (row["replays"], row["decode_steps"]) == (4, 12)
    runs["shared"][1]["captures"] = [2]
    with pytest.raises(RuntimeError, match="warm"):
        summarize(runs, checks)
    checks["shared"]["matched"] = 17
    with pytest.raises(RuntimeError, match="acceptance"):
        summarize(runs, checks)


def test_frontier_drops_slower_or_equal_strategies_that_cost_more():
    sizes = {"off": 0, "two": 6, "eight": 25, "both": 31, "separate": 186}
    times = {"off": 9, "two": 8, "eight": 8.5, "both": 7, "separate": 7}
    checks = {k: {"resident_bytes": v} for k, v in sizes.items()}
    rows = {k: {"seconds": v} for k, v in times.items()}
    assert frontier(rows, checks) == ["off", "two", "both"]
    checks["eight"]["resident_bytes"] = 6
    rows["eight"]["seconds"] = 6
    assert frontier(rows, checks) == ["off", "eight"]
