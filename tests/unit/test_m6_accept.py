"""M6 整合驗收不能因輸出剛好一樣，就把零命中或輪流單跑算通過。"""

from types import SimpleNamespace

import pytest
import torch

from engine.cache.prefix import PrefixStore
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from tools.golden.muse_prompts import TINY_SHA256
from tools.m6 import accept


@pytest.fixture(scope="module")
def tiny():
    model, prompts, source = accept._load("tiny-muse", None, "cpu")
    assert "synthetic" in source and accept._digest(prompts) != TINY_SHA256
    assert {k: len(v) for k, v in prompts.items()} == accept.TOKEN_COUNTS
    ids = {k: prompts[k] for k in ("raw_repeat", "raw_one_word")}
    with torch.inference_mode():
        return model, ids, accept._alone(model, ids)


def test_qwen_fixed_prompts(tiny_qwen3_8):
    prompts = accept._qwen_inputs(tiny_qwen3_8)
    assert tuple(prompts) == tuple(p.id for p in accept.PROMPTS)
    assert len(prompts) == 20
    assert all(len(prompts[k]) > 2048 for k in accept.LONG_PROMPT_IDS)


@pytest.mark.parametrize("fault", [None, "miss", "serialized", "scope", "drift"])
@torch.inference_mode()
def test_real_prefix_and_independent_failure_gates(tiny, fault, monkeypatch):
    model, prompts, alone = tiny
    if fault == "miss":
        monkeypatch.setattr(PrefixStore, "restore", lambda self, seq: 0)
    if fault == "serialized":
        step = LLMEngine.step

        def hide_joint_steps(engine):
            result = step(engine)
            engine.last_batch = engine.last_batch[:1]
            return result

        monkeypatch.setattr(LLMEngine, "step", hide_joint_steps)
    if fault == "scope":
        restore = PrefixStore.restore

        def leak(store, seq):
            if seq.prefix_scope == "other":
                return 128
            return restore(store, seq)

        monkeypatch.setattr(PrefixStore, "restore", leak)
    if fault == "drift":
        alone = {k: v.copy() for k, v in alone.items()}
        alone["raw_one_word"][19] ^= 1
    result = accept._sweep(model, prompts, alone, tuple(prompts), 2, 128)
    assert result["passed"] is (fault is None)
    assert result["idle_after_clear"]
    assert result["scope_isolated"] is (fault != "scope")
    assert result["warm_hit"] is (fault != "miss")
    assert result["peak_decode_batch"] == (1 if fault == "serialized" else 2)
    if fault == "drift":
        assert result["cases"]["raw_one_word"]["first_diff"] == 19
    if fault is None:
        assert result["cases"]["raw_repeat"]["hit_tokens"] == 640
        assert all(
            len(r["output_ids"]) == 64 and r["joint_decode_steps"] > 0
            for r in result["cases"].values()
        )


def test_all_orders_and_limits_preserve_full_inventory(monkeypatch):
    model = SimpleNamespace(cfg=SimpleNamespace(max_position_embeddings=8192), dtype=torch.float32)
    prompts = {k: [5] * n for k, n in accept.TOKEN_COUNTS.items()}
    monkeypatch.setattr(accept, "_load", lambda *args: (model, prompts, "fixture"))
    monkeypatch.setattr(accept, "_alone", lambda model, prompts: {k: [1] * 64 for k in prompts})
    seen = []

    def sweep(model, prompts, alone, order, n, interval):
        seen.append((n, order))
        return {"passed": n != 8}

    monkeypatch.setattr(accept, "_sweep", sweep)
    report = accept.run("tiny-muse")
    assert not report["passed"]
    short = tuple(k for k in prompts if k not in accept.LONG_PROMPT_IDS)
    assert seen == [
        (n, order)
        for n in (2, 4, 8)
        for order in (short, short[::-1], ("raw_long", "raw_one_word", "chat_long_doc", "chat_zh"))
    ]
    model.cfg.max_position_embeddings = 2515
    with pytest.raises(ValueError, match="context"):
        accept.run("tiny-muse")
    del prompts["raw_long"]
    with pytest.raises(ValueError, match="inventory"):
        accept.run("tiny-muse")


@pytest.mark.parametrize("model", ["muse", "qwen"])
def test_release_requires_device_and_local_weights(model, tmp_path):
    with pytest.raises(ValueError, match="release"):
        accept.run(model, tmp_path, "cpu")
    with pytest.raises(ValueError, match="release"):
        accept.run(model, None, "cuda")


def test_gpu_headroom_includes_snapshot_cost(tiny, monkeypatch):
    model, ids, _ = tiny
    fake = SimpleNamespace(
        device=torch.device("cuda"),
        cache_spec=model.cache_spec,
        dtype=torch.bfloat16,
        cfg=model.cfg,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5 * 2**20, 8 * 2**20))
    with pytest.raises(ValueError, match="budget"):
        accept._engine(fake, ids.values(), 2, 128)


def test_thousand_bf16_requests_with_scope_changes_and_abort(tiny_qwen3_8):
    model = load_qwen3_8(tiny_qwen3_8, torch.bfloat16, request_local=True)[0]
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=64,
            prefix_entries=2,
            prefix_interval=64,
            scheduler=SchedulerConfig(max_num_seqs=4, max_model_len=128),
        ),
    )
    params = SamplingParams(max_tokens=2, ignore_eos=True, temperature=0)
    originals = {}
    for n in range(250):
        prompt = [n % 7 + 4] * 65
        first, cancel, repeated, other = [engine.add_request(prompt, params) for _ in range(4)]
        other.prefix_scope = "other"
        engine.step()
        engine.abort(cancel)
        assert cancel.finish_reason == "abort"
        while engine.has_unfinished():
            engine.step()
            assert engine.last_step_ran
        for seq in (first, repeated, other):
            assert seq.finish_reason == "length"
            assert originals.setdefault(n % 7, seq.output_ids) == seq.output_ids
        assert other.prefix_hit_tokens == 0 and repeated.prefix_hit_tokens == 65
    store = engine.cache.prefix
    store.clear()
    engine.cache.check_idle()
    assert store.stats.lookups == 1000
    assert store.stats.hits == store.stats.saves == store.stats.evictions == 500
    assert store.stats.reused_tokens == 32500
