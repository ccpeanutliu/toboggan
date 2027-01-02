from types import SimpleNamespace

import pytest

from tools.m7.capacity import inventory, layout


def test_storage():
    spec = SimpleNamespace(kv_bytes_per_token=4, state_bytes_per_seq=64)
    shapes = {
        "layers.0.mlp.up_proj.weight": (33, 32),
        "layers.0.linear_attn.conv1d.weight": (2, 1, 4),
        "lm_head.weight": (2, 32),
    }
    r = inventory(shapes, spec, context=17, batch=2, workspace_bytes=10)
    assert r["parameter_bytes"] == dict(bf16=2256, fp8=1202, fp4=705)
    assert r["total_bytes"]["fp4"] == 705 + 256 + 128 + 10
    assert r["layers"]["0"]["fp8_scales"] == 2
    assert r["candidates"] == 1
    with pytest.raises(ValueError):
        inventory(shapes, spec, context=0, batch=2, workspace_bytes=0)


def test_meta_matches_tiny(tiny_qwen3_8):
    import torch

    from engine.loader.safetensors import load_qwen3_8

    shapes, spec = layout(tiny_qwen3_8, "qwen")
    actual, _ = load_qwen3_8(tiny_qwen3_8, torch.bfloat16)
    assert spec == actual.cache_spec
    assert shapes == {k: tuple(t.shape) for k, t in actual.named_parameters()}
