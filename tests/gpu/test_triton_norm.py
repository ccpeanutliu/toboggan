"""M4-A 以 CUDA 上的 PyTorch reference 驗證融合版的 BF16 結果。"""

import os
from unittest.mock import patch

import pytest
import torch

from engine.kernels.reference.norm import rms_norm

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def fused():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("目前只在 sm89 啟用")
    from engine.kernels.triton_norm import rms_norm as kernel

    return kernel


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 8, 15, 16, 127, 128, 2048])
def test_exact(fused, rows, monkeypatch):
    from engine.kernels import triton_norm

    def unexpected(*args):
        pytest.fail("符合條件的輸入不應退回 reference")

    monkeypatch.setattr(triton_norm, "reference", unexpected)
    rng = torch.Generator(device="cuda").manual_seed(77)
    for scale in (0, 1e-4, 1, 1000):
        x = (torch.randn(rows, 1024, device="cuda", generator=rng) * scale).bfloat16()
        weight = torch.randn(1024, device="cuda", generator=rng).bfloat16()
        original = x.clone(), weight.clone()
        out = fused(x, weight, 1e-6)
        torch.testing.assert_close(out, rms_norm(x, weight, 1e-6), atol=0, rtol=0)
        assert torch.equal(x, original[0]) and torch.equal(weight, original[1])


def test_fallback(fused, monkeypatch):
    from engine.kernels import triton_norm

    monkeypatch.setattr(triton_norm, "_rms_norm", None)
    x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, device="cuda", dtype=x.dtype)
    for values, weight in (
        (x.cpu(), w.cpu()),
        (x[:, :512], w[:512]),
        (x.float(), w.float()),
        (x, w.float()),
        (x.view(1, 2, 1024), w),
        (x[:, ::2], w[::2]),
        (x.t().contiguous().t(), w),
        (x, w.repeat_interleave(2)[::2]),
        (x[:0], w),
        (x.detach().requires_grad_(), w),
    ):
        out = fused(values, weight, 1e-6)
        assert torch.equal(out, rms_norm(values, weight, 1e-6))
        assert out.requires_grad == values.requires_grad


def test_real_model(fused):
    """以同一組 0.8B 權重比較逐層、單條 greedy 和混批分頁 cache。"""
    from engine.cache.contiguous import SequenceCache
    from engine.core.engine import EngineConfig, LLMEngine
    from engine.core.greedy import greedy
    from engine.core.scheduler import SchedulerConfig
    from engine.core.sequence import Batch, SamplingParams
    from engine.kernels.registry import TRITON_RMS_NORM
    from engine.loader.safetensors import load_qwen3_8
    from tools.layerdiff.diff import Capture

    path = os.environ.get("MODEL_DIR")
    if not path:
        pytest.skip("設定 MODEL_DIR 指向本機 Qwen3.5-0.8B")
    model, _ = load_qwen3_8(path, torch.bfloat16, "cuda", prefer=(TRITON_RMS_NORM, "reference"))
    assert model.K.rms_norm is fused and model.cfg.hidden_size == 1024
    prompts = [list(range(101, 101 + n)) for n in (1, 7, 16, 65, 128)]
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

    def run():
        capture = Capture(model)
        try:
            ids = prompts[-1]
            model.forward(
                Batch.single(ids, 0, True, model.device),
                SequenceCache.for_model(model, len(ids)),
                all_positions=True,
            )
        finally:
            capture.close()
        alone = [greedy(model, ids, params.max_tokens, stop_at_eos=False) for ids in prompts]
        engine = LLMEngine(
            model,
            EngineConfig(
                num_kv_blocks=64, scheduler=SchedulerConfig(max_num_seqs=5, max_model_len=160)
            ),
        )
        batch = engine.generate(prompts, params)
        engine.cache.check_idle()
        assert len(batch) == len(prompts)
        assert all(s.error is None and s.finish_reason == "length" for s in batch)
        return capture.outputs, alone, [s.output_ids for s in batch]

    with patch.object(model.K, "rms_norm", rms_norm):
        baseline, single_ref, batch_ref = run()
    outputs, single, batch = run()
    assert outputs.keys() == baseline.keys() and "final" in outputs
    for name in outputs:
        torch.testing.assert_close(outputs[name], baseline[name], rtol=0, atol=0, msg=name)
    # 此處驗證替換 kernel 前後的輸出。合成 ID 在 reference 也有單筆與混批分歧，
    # 另以 tools.m2_invariance 的固定題組追蹤批次一致性。
    assert single == single_ref
    assert batch == batch_ref
