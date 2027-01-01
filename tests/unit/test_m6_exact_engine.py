import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8

P = SamplingParams(temperature=0, ignore_eos=True, max_tokens=8)


@pytest.mark.parametrize("n", [64, 65, 128, 129])
def test_bf16_cache_keeps_original_geometry(tiny_qwen3_8, n):
    model = load_qwen3_8(tiny_qwen3_8, torch.bfloat16, request_local=True)[0]
    cfg = EngineConfig(
        num_kv_blocks=64,
        prefix_entries=2,
        prefix_interval=64,
        scheduler=SchedulerConfig(max_num_seqs=3, max_model_len=160),
    )
    engine = LLMEngine(model, cfg)
    prompt = list(range(n))
    alt = prompt[:-1] + [202]
    with torch.inference_mode():
        (first,) = engine.generate([prompt], P)
        assert first.prefix_hit_tokens == 0
        a, b, c = engine.generate([prompt, alt, prompt], P)
    assert not engine.config.scheduler.chunked_prefill
    assert [x.prefix_hit_tokens for x in [a, b, c]] == [n if n > 64 else 0, 0, n if n > 64 else 0]
    assert not any(x.error for x in [first, a, b, c])
    assert first.output_ids == a.output_ids == c.output_ids
    engine.cache.prefix.clear()
    engine.cache.check_idle()


def test_bf16_requires_independent_projections(tiny_qwen3_8):
    model = load_qwen3_8(tiny_qwen3_8, torch.bfloat16, request_local=False)[0]
    with pytest.raises(ValueError, match="request_local"):
        LLMEngine(model, EngineConfig(num_kv_blocks=256, prefix_entries=1))
