"""Exercise the real BF16 workers with a tiny checkpoint, without claiming a 27B run."""

import pytest
import torch

from tools.verify_a100.__main__ import configuration, execute


@pytest.mark.gpu
def test_bf16_smoke_workers_and_resume(tiny_qwen3_8, tmp_path, monkeypatch):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires native CUDA BF16")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    config = configuration(tiny_qwen3_8, tmp_path).replace(
        'device_map = "auto"', 'device_map = "cuda:0"\nmax_new_tokens = 4'
    )
    (tmp_path / "config.toml").write_text(config)
    for resumed in (False, True):
        for name in ("golden_one", "diff_one"):
            stage = {}
            execute(tmp_path, name, stage, True)
            assert stage.get("resumed", False) is resumed
            assert stage["passed"] == 1
            assert stage["peak"]["allocated_bytes"] > 0
