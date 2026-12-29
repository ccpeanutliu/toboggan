"""M4-B 的 33 列反例。用原本單筆 greedy 作基準，不假設每張卡的結果都相同。"""

import os
from pathlib import Path

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("hf_conv", [False, True])
def test_real_request_local_keeps_solo_greedy(hf_conv):
    path = Path(os.environ.get("MODEL_DIR", "~/models/Qwen3.5-0.8B")).expanduser()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not path.is_dir():
        pytest.skip("需要本機 Qwen3.5-0.8B 與支援 BF16 的 CUDA")
    if hf_conv and torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("需要 sm89")
    base, _ = load_qwen3_8(path, torch.bfloat16, "cuda", hf_conv=hf_conv)
    inputs = [[101], [101] * 31, [101] * 32, [456] * 32]
    expected = [greedy(base, p, 2, stop_at_eos=False) for p in inputs]
    del base
    fixed, _ = load_qwen3_8(path, torch.bfloat16, "cuda", request_local=True, hf_conv=hf_conv)
    engine = LLMEngine(
        fixed,
        EngineConfig(num_kv_blocks=64, scheduler=SchedulerConfig(max_num_seqs=8, max_model_len=64)),
    )
    for indices in ((0, 1), (0, 2), (3, 0), (1, 0, 2, 3)):
        steps = engine.num_steps
        seqs = engine.generate(
            [inputs[i] for i in indices],
            SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
        )
        assert engine.num_steps - steps == 2
        assert all(
            s.error is None and s.finish_reason == "length" and not s.num_preemptions for s in seqs
        )
        assert [s.output_ids for s in seqs] == [expected[i] for i in indices]
        engine.cache.check_idle()
