"""M4-I: exercise actual BF16 preemption and graph replay with the M4-E pressure case."""

from pathlib import Path

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from tools.common.config import load_config, model_config


@pytest.mark.gpu
def test_chunked_restore_on_sm89():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires sm89")
    cfg = model_config(load_config("configs/proxy.qwen3_5_0_8b.toml"), "qwen3_5_0_8b")
    if not Path(cfg["path"]).is_dir():
        pytest.skip("requires local Qwen3.5-0.8B")
    model, _ = load_qwen3_8(
        cfg["path"],
        torch.bfloat16,
        "cuda",
        request_local=True,
        hf_conv=True,
        decode_graphs=(2, 8),
        share_graph_state=True,
    )
    with pytest.raises(ValueError, match="divisible by 64"):
        LLMEngine(
            model,
            EngineConfig(
                num_kv_blocks=16,
                scheduler=SchedulerConfig(
                    max_model_len=32, max_num_batched_tokens=4, chunked_prefill=True
                ),
            ),
        )
    prompts = [[i + 1] * 7 for i in range(8)]
    expected = [greedy(model, p, 8, stop_at_eos=False) for p in prompts]
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=16,
            block_size=4,
            scheduler=SchedulerConfig(
                max_model_len=32, max_num_seqs=8, max_num_batched_tokens=64, chunked_prefill=True
            ),
        ),
    )
    seqs = eng.generate(prompts, SamplingParams(temperature=0, ignore_eos=True, max_tokens=8))
    assert [s.output_ids for s in seqs] == expected
    assert eng.scheduler.num_preemptions > 0
    assert model.decode_graphs.replays > 0
    eng.cache.check_idle()

    # Two 65-token prompts each occupy 17 pages. They cannot both grow
    # beyond 68 tokens, forcing a restore that actually spans chunks.
    prompts = [[1, 2, 3, 4] * 16 + [i] for i in (5, 6)]
    expected = [greedy(model, p, 8, stop_at_eos=False) for p in prompts]
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=34,
            block_size=4,
            scheduler=SchedulerConfig(
                max_model_len=80, max_num_seqs=2, max_num_batched_tokens=64, chunked_prefill=True
            ),
        ),
    )
    seqs = eng.generate(prompts, SamplingParams(temperature=0, ignore_eos=True, max_tokens=8))
    assert eng.scheduler.num_preemptions > 0
    assert [s.output_ids for s in seqs] == expected
    eng.cache.check_idle()
