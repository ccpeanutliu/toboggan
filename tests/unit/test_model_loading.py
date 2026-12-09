"""Config 解析與權重 loader 的規則。"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from engine.cache.contiguous import SequenceCache
from engine.loader.safetensors import LoadError, load_qwen3_8, map_name
from engine.models.config import ModelConfigError, Qwen3_8Config
from tests.support.tiny import qwen3_8_text_config


def vlm_config(**text_overrides) -> dict:
    return {
        "model_type": "qwen3_5",
        "tie_word_embeddings": text_overrides.get("tie_word_embeddings", False),
        "text_config": qwen3_8_text_config() | text_overrides,
    }


def test_tiny_config_parses():
    cfg = Qwen3_8Config.from_dict(vlm_config())
    assert cfg.gdn_layers == [0, 1, 2, 4, 5, 6]
    assert cfg.attention_layers == [3, 7]
    assert cfg.conv_dim == 4 * 8 * 2 + 12 * 8
    assert not cfg.tie_word_embeddings


@pytest.mark.parametrize(
    "override, match",
    [
        ({"some_new_switch": 1}, "不認得的 key"),
        ({"attn_output_gate": False}, "attn_output_gate"),
        ({"output_gate_type": "sigmoid"}, "output_gate_type"),
        ({"mamba_ssm_dtype": "bfloat16"}, "mamba_ssm_dtype"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"full_attention_interval": 2}, "full_attention_interval"),
        ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
    ],
)
def test_config_rejects_what_would_change_the_math(override, match):
    with pytest.raises(ModelConfigError, match=match):
        Qwen3_8Config.from_dict(vlm_config(**override))


def test_config_rejects_other_architectures_and_tie_mismatch():
    with pytest.raises(ModelConfigError, match="model_type"):
        Qwen3_8Config.from_dict({"model_type": "qwen4_moe", "text_config": {}})
    raw = vlm_config()
    raw["tie_word_embeddings"] = True
    with pytest.raises(ModelConfigError, match="tie_word_embeddings"):
        Qwen3_8Config.from_dict(raw)


def test_text_only_config_and_generation_eos(tmp_path):
    text = qwen3_8_text_config()
    (tmp_path / "config.json").write_text(json.dumps(text))
    assert Qwen3_8Config.from_dir(tmp_path).eos_token_ids == (text["eos_token_id"],)
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [5, 6]}))
    assert Qwen3_8Config.from_dir(tmp_path).eos_token_ids == (5, 6)


def test_map_name():
    assert (
        map_name("model.language_model.layers.0.mlp.up_proj.weight")
        == "layers.0.mlp.up_proj.weight"
    )
    assert map_name("model.layers.0.mlp.up_proj.weight") == "layers.0.mlp.up_proj.weight"
    assert map_name("lm_head.weight") == "lm_head.weight"
    assert map_name("model.visual.blocks.0.attn.qkv.weight") is None
    assert map_name("mtp.fc.weight") is None


def _copy_checkpoint(src, dst):
    dst.mkdir()
    for f in src.iterdir():
        if f.is_file():
            (dst / f.name).write_bytes(f.read_bytes())
    return load_file(dst / "model.safetensors")


def test_loader_reports_ignored_parts(tiny_qwen3_8):
    model, report = load_qwen3_8(tiny_qwen3_8, torch.bfloat16)
    assert report.ignored == {"model.visual.": 21}
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert not any(p.is_meta for p in model.parameters())


@pytest.mark.parametrize("case", ["missing", "extra", "shape"])
def test_loader_rejects_incomplete_or_mismatched_checkpoints(tiny_qwen3_8, tmp_path, case):
    path = tmp_path / "ckpt"
    state = _copy_checkpoint(tiny_qwen3_8, path)
    key = "model.language_model.layers.0.linear_attn.A_log"
    if case == "missing":
        del state[key]
    elif case == "extra":
        state["model.language_model.layers.0.linear_attn.new_thing"] = torch.zeros(3)
    else:
        state[key] = torch.zeros(state[key].numel() + 1)
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(
        LoadError, match={"missing": "缺少", "extra": "沒有的參數", "shape": "形狀"}[case]
    ):
        load_qwen3_8(path, torch.float32)


def test_missing_rope_factor_and_head_dim_use_hf_defaults():
    from transformers.models.qwen3_5 import Qwen3_5TextConfig

    text = qwen3_8_text_config()
    del text["partial_rotary_factor"], text["rope_parameters"]["partial_rotary_factor"]
    del text["head_dim"]
    cfg = Qwen3_8Config.from_dict({"model_type": "qwen3_5", "text_config": text})
    hf = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    assert cfg.partial_rotary_factor == hf.rope_parameters["partial_rotary_factor"] == 0.25
    assert cfg.head_dim == hf.head_dim == 256


def test_missing_required_key_is_a_config_error():
    text = qwen3_8_text_config()
    del text["linear_num_value_heads"]
    with pytest.raises(ModelConfigError, match="linear_num_value_heads"):
        Qwen3_8Config.from_dict({"model_type": "qwen3_5", "text_config": text})


@pytest.mark.parametrize("same", [True, False])
def test_tied_checkpoint_with_a_separate_lm_head(tmp_path, same):
    from tests.support.tiny import save_tiny

    path = save_tiny("qwen3_8", tmp_path / "tied", tie=True)
    state = load_file(path / "model.safetensors")
    embed = state["model.language_model.embed_tokens.weight"]
    state["lm_head.weight"] = embed.clone() if same else embed + 1
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})
    if same:
        _, report = load_qwen3_8(path, torch.float32)
        assert report.ignored["lm_head.weight (tied)"] == 1
    else:
        with pytest.raises(LoadError, match="tie_word_embeddings"):
            load_qwen3_8(path, torch.float32)


def test_a_failed_forward_poisons_the_cache(tiny_qwen3_8, monkeypatch):
    from engine.core.sequence import Batch

    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    cache = SequenceCache.for_model(model, 8)
    with pytest.raises(ValueError, match="只能放"):
        model.forward(Batch.single(list(range(9)), 0, True), cache)
    assert not cache.broken  # 事前檢查擋下來的，state 沒被動過

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(model.layers[3].self_attn, "forward", boom)
    with pytest.raises(RuntimeError, match="boom"):
        model.forward(Batch.single([1, 2, 3], 0, True), cache)
    assert cache.broken and cache.num_tokens == 0
    monkeypatch.undo()
    with pytest.raises(ValueError, match="不能再用"):
        model.forward(Batch.single([1, 2, 3], 0, True), cache)
