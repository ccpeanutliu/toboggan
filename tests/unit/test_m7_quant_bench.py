import pytest
import torch

from engine.loader.safetensors import load_qwen3_8
from tools.m7.quant_bench import project, run


@pytest.mark.parametrize("mode", ["fp8", "fp4"])
def test_projection_scope(mode, tiny_qwen3_8):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    before = model.embed_tokens.weight.detach().clone()
    with torch.inference_mode():
        counts = project(model, mode)
    assert counts["converted"] > 0
    assert counts["dense_bytes"] > counts["encoded_bytes"]
    assert torch.equal(before, model.embed_tokens.weight)
    with pytest.raises(ValueError):
        project(model, "fp3")


def test_all_modes_and_same_inputs(tiny_qwen3_8):
    report = run(tiny_qwen3_8, "cpu")
    assert not report["release_qualified"]
    assert set(report["reports"]) == {"dense", "fp8", "fp4"}
    for case, ids in report["inputs"].items():
        for mode, row in report["reports"].items():
            entry = row["cases"][case]
            assert entry["metrics"]["positions"] == len(ids) - 1
            assert len(entry["runs"]) == 3
            if mode == "dense":
                assert entry["generated_match"] and entry["metrics"]["numerical_screen"]
