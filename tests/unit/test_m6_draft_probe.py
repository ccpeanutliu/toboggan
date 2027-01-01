"""The draft inventory must never infer execution readiness from configuration."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tools.m6.draft_probe import main, probe


@pytest.fixture
def inventory(tmp_path):
    cfg = {
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        "attn_output_gate": True,
        "attention_bias": False,
        "hidden_size": 8,
        "head_dim": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 12,
        "vocab_size": 32,
    }
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": cfg}))
    shapes = {
        "model.language_model.embed_tokens": (32, 8),
        "mtp.fc": (8, 16),
        "mtp.pre_fc_norm_embedding": (8,),
        "mtp.pre_fc_norm_hidden": (8,),
        "mtp.norm": (8,),
        "mtp.layers.0.input_layernorm": (8,),
        "mtp.layers.0.post_attention_layernorm": (8,),
        "mtp.layers.0.self_attn.q_norm": (4,),
        "mtp.layers.0.self_attn.k_norm": (4,),
        "mtp.layers.0.self_attn.q_proj": (16, 8),
        "mtp.layers.0.self_attn.o_proj": (8, 8),
        "mtp.layers.0.self_attn.k_proj": (4, 8),
        "mtp.layers.0.self_attn.v_proj": (4, 8),
        "mtp.layers.0.mlp.up_proj": (12, 8),
        "mtp.layers.0.mlp.down_proj": (8, 12),
        "mtp.layers.0.mlp.gate_proj": (12, 8),
    }
    return {k + ".weight": torch.zeros(s, dtype=torch.bfloat16) for k, s in shapes.items()}


def _index(root, mapping):
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def test_config_index_partial_and_readable_inventory(tmp_path, inventory):
    assert probe(tmp_path)["status"] == "config_only"
    mapping = {k: "a.safetensors" if k.startswith("mtp.") else "b.safetensors" for k in inventory}
    _index(tmp_path, mapping)
    assert probe(tmp_path)["status"] == "index_only"
    save_file(
        {k: v for k, v in inventory.items() if k.startswith("mtp.")}, tmp_path / "a.safetensors"
    )
    result = probe(tmp_path)
    assert result["status"] == "partial_inventory"
    assert result["mtp_headers_read"] == 15
    save_file(
        {k: v for k, v in inventory.items() if not k.startswith("mtp.")}, tmp_path / "b.safetensors"
    )
    path = tmp_path / "out.json"
    main(["--model-dir", str(tmp_path), "--output", str(path)])
    result = json.loads(path.read_text())
    assert result["status"] == "draft_headers_match"
    assert result["runtime_verified"] is False
    assert str(tmp_path) not in path.read_text()


@pytest.mark.parametrize("bad", ["dtype", "shape", "missing", "extra", "embedding"])
def test_refuse_incompatible_unindexed_headers(tmp_path, inventory, bad):
    key = "mtp.layers.0.self_attn.q_proj.weight"
    if bad == "dtype":
        inventory[key] = inventory[key].float()
    elif bad == "shape":
        inventory[key] = inventory[key][:8]
    elif bad == "missing":
        del inventory[key]
    elif bad == "extra":
        inventory["mtp.layers.1.self_attn.q_proj.weight"] = inventory[key].clone()
    else:
        del inventory["model.language_model.embed_tokens.weight"]
    save_file(inventory, tmp_path / "model.safetensors")
    assert probe(tmp_path)["status"] == "incompatible_inventory"


def test_duplicate_and_untrusted_shard_paths(tmp_path, inventory):
    _index(tmp_path, {"x": "../model.safetensors"})
    with pytest.raises(ValueError, match="invalid shard"):
        probe(tmp_path)
    _index(tmp_path, {"x": "model.safetensors"})
    save_file(inventory, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="disagree"):
        probe(tmp_path)
    (tmp_path / "model.safetensors.index.json").unlink()
    save_file(inventory, tmp_path / "second.safetensors")
    with pytest.raises(ValueError, match="duplicate"):
        probe(tmp_path)


def test_untied_head_required_and_unsupported_config(tmp_path, inventory):
    path = tmp_path / "config.json"
    cfg = json.loads(path.read_text())
    cfg["text_config"]["tie_word_embeddings"] = False
    path.write_text(json.dumps(cfg))
    save_file(inventory, tmp_path / "model.safetensors")
    assert probe(tmp_path)["missing_keys"] == ["lm_head.weight"]
    cfg["text_config"]["mtp_num_hidden_layers"] = True
    path.write_text(json.dumps(cfg))
    assert probe(tmp_path)["status"] == "unsupported_layout"


def test_muse_main_index_does_not_imply_assistant_availability(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"muse_glimmer"}')
    _index(tmp_path, {"lm_head.weight": "model.safetensors"})
    result = probe(tmp_path)
    assert result["status"] == "separate_assistant_required"
    assert result["mtp_headers_read"] == 0 and result["inventory"]["missing_shards"] == 1
    assert result["runtime_verified"] is False
