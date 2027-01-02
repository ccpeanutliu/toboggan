"""M7-I. Separate failures in reference logits, greedy generation and stop reasons."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from engine.loader.safetensors import load_qwen3_8
from engine.parallel.model import shard_model
from engine.parallel.workers import run_workers
from tests.support.tiny import build_tiny_muse
from tools.m7 import tp


def test_qwen_and_muse_gloo(tmp_path, tiny_qwen3_8):
    (tmp_path / "qwen").symlink_to(tiny_qwen3_8, target_is_directory=True)
    build_tiny_muse(seed=0).save_pretrained(tmp_path / "muse")
    controls = {key: tp._observe(model) for key, model in tp._load(tmp_path)}
    ranks = run_workers(2, tp._worker, tmp_path, timeout=120)
    report = tp._compare(controls, ranks)
    assert set(report) == {"qwen", "muse"}
    for row in report.values():
        assert row["passed"] and row["kv_heads"] == [1, 1]
        assert row["max_abs_logit_error"] < 1e-5
        assert [b["peak_joint"] for b in row["batches"].values()] == [1, 2, 4, 8]


@pytest.mark.parametrize("field", ["output_ids", "finish_reason", "peak_joint", "scores"])
def test_every_rank_is_checked(field):
    reference = {
        "muse": {
            "scores": [[0.3, -0.6]],
            "kv_heads": 2,
            "batches": {"1": {"output_ids": [[6]], "finish_reason": ["length"], "peak_joint": 1}},
        }
    }
    observations = [deepcopy(reference), deepcopy(reference)]
    assert tp._compare(reference, observations)["muse"]["passed"]
    if field == "scores":
        observations[1]["muse"]["scores"][0][0] += 0.01
    else:
        observations[1]["muse"]["batches"]["1"][field] = None
    assert not tp._compare(reference, observations)["muse"]["passed"]


def test_refuse_unknown_runtime(monkeypatch, tiny_qwen3_8):
    with pytest.raises(ValueError, match="Gloo"):
        shard_model(None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    model = load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=False)[0]
    with pytest.raises(ValueError, match="request_local"):
        shard_model(model)
    model.request_local = True
    orig = model.cfg
    model.cfg = replace(orig, conv_kernel_size=8)
    with pytest.raises(ValueError, match="GDN dimensions"):
        shard_model(model)
    model.cfg = orig
    part = shard_model(model)
    with pytest.raises(ValueError, match="unpartitioned"):
        shard_model(part)
    with pytest.raises(ValueError, match="CPU FP32"):
        shard_model(model.bfloat16())


def test_tp_acceptance_checks_rank_disagreement():
    from tools.m7.tp_accept import _evaluate

    rows = {
        name: {
            width: {plan: {"passed": True} for plan in ("forward", "reverse", "long")}
            for width in ("2", "4", "8")
        }
        for name in ("tiny-muse", "tiny-qwen")
    }
    assert _evaluate([rows, rows], 2)["passed"]
    assert not _evaluate([{}, {}], 2)["passed"]
    incomplete = deepcopy(rows)
    del incomplete["tiny-qwen"]["8"]["long"]
    assert not _evaluate([incomplete, incomplete], 2)["passed"]
    diff = deepcopy(rows)
    diff["tiny-muse"]["2"]["forward"]["passed"] = False
    report = _evaluate([rows, diff], 2)
    assert not report["ranks_agree"] and not report["passed"]
    assert report["disagreements"] == {"1": diff}
    assert not _evaluate([diff, diff], 2)["passed"]
    with pytest.raises(ValueError, match="missing"):
        _evaluate([rows], 2)


def test_tp_acceptance_catches_false_joint_decode(tiny_qwen3_8, monkeypatch):
    from engine.core.engine import LLMEngine
    from tools.m7 import tp_accept as gate

    model = load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)[0]
    prompts = {"a": [8, 9, 10], "b": [56, 48]}
    ref = gate._alone(model, prompts)
    assert gate._sweep(model, prompts, ref, tuple(prompts), 2)["passed"]
    base = LLMEngine.step

    def hide(engine):
        result = base(engine)
        engine.last_batch = engine.last_batch[:1]
        return result

    monkeypatch.setattr(LLMEngine, "step", hide)
    row = gate._sweep(model, prompts, ref, tuple(prompts), 2)
    assert not row["passed"] and row["peak_decode_batch"] == 1
    assert all(case["first_diff"] is None for case in row["cases"].values())
