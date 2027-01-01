import hashlib
import json
from pathlib import Path

import pytest

from tools import deepseek_preflight as ds
from tools.common.config import load_config, model_config

CONFIG = Path(__file__).resolve().parents[2] / "configs/m5.deepseek.toml"


def test_release_is_pinned_without_qwen_assumptions():
    cfg = load_config(CONFIG)
    model = model_config(cfg, ds.MODEL)
    assert (model["served_name"], model["revision"]) == (ds.REPO, ds.REVISION)
    manifest = CONFIG.parents[1] / model["expected_sha256_file"]
    assert ds.sha256_file(manifest) == ds.MANIFEST_SHA256
    names = [line.split("  ")[1] for line in manifest.read_text().splitlines()]
    assert len(names) == len(set(names)) == 62
    assert {n for n in names if n.endswith(".safetensors")} == {
        f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)
    }
    model["revision"] = "main"
    with pytest.raises(ValueError, match="pinned"):
        ds.inspect_release(cfg, 8192, 1, False)


def test_bad_manifest_rejected_before_reading_artifacts(tmp_path):
    path = tmp_path / "manifest"
    path.write_text("")
    with pytest.raises(ValueError, match="manifest"):
        ds.verify_files(tmp_path, path)


def test_metadata_hashes_and_weight_checks_are_separate(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest"
    manifest.write_text(
        hashlib.sha256(b"abc").hexdigest() + "  config.json\n" + "0" * 64 + "  x.safetensors\n"
    )
    monkeypatch.setattr(ds, "MANIFEST_SHA256", ds.sha256_file(manifest))
    path = tmp_path / "config.json"
    path.write_text("abc")
    assert ds.verify_files(tmp_path, manifest) == {"x.safetensors"}
    path.write_text("xyz")
    with pytest.raises(ValueError, match="config.json"):
        ds.verify_files(tmp_path, manifest)


def test_missing_scales_and_wrong_shards():
    tensors = {
        f"layers.0.ffn.experts.0.w{i}.{kind}": "shard"
        for i in range(1, 4)
        for kind in ("weight", "scale")
    }
    index = {"metadata": {"total_size": 110}, "weight_map": tensors}
    text = dict(num_hidden_layers=1, n_routed_experts=1)
    assert ds.inventory(index, {"shard"}, text)["scale_tensors"] == 3
    with pytest.raises(ValueError, match="shards"):
        ds.inventory(index, {"shard", "extra"}, text)
    key = "layers.0.ffn.experts.0.w1."
    del tensors[key + "scale"]
    with pytest.raises(ValueError, match="incomplete expert"):
        ds.inventory(index, {"shard"}, text)
    tensors[key + "scale"] = "shard"
    del tensors[key + "weight"]
    with pytest.raises(ValueError, match="orphan"):
        ds.inventory(index, {"shard"}, text)


def test_only_cache_owners_and_routed_expert_storage():
    text = dict(
        max_position_embeddings=1024,
        num_hidden_layers=4,
        sliding_window=8,
        head_dim=32,
        compress_ratios=[0, 2, 2, 1],
        kv_source_layer_ids=[1, 3],
        index_head_dim=16,
        hidden_size=64,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        engram_num_embeddings=[16, 32],
        engram_head_dim=32,
    )
    one = ds.estimate(text, 5, 1)
    assert one["selected_state_bytes"] == dict(
        window_bf16=2048, compressed_bf16=448, index_keys_bf16=224, kv_and_score_tail_fp32=512
    )
    assert one["selected_weight_bytes"] == dict(
        experts_fp4=98304, expert_scales=6144, engram_fp8=1536, engram_scales=48
    )
    two = ds.estimate(text, 5, 2)
    assert two["selected_state_total"] == one["selected_state_total"] * 2
    assert two["selected_weight_total"] == one["selected_weight_total"]
    for ctx, batch in ((0, 1), (1025, 1), (5, 0)):
        with pytest.raises(ValueError):
            ds.estimate(text, ctx, batch)


class DemoTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["thinking_mode"] == "chat"
        assert kwargs["add_generation_prompt"] is False
        assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"arg": 1}
        return "hello"

    def encode(self, actual, add_special_tokens):
        assert not add_special_tokens
        return [1, 2]

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return "hello"


def test_text_and_token_round_trip():
    tok = DemoTokenizer()
    case = [{"tool_calls": [{"function": {"arguments": '{"arg":1}'}}]}]
    assert ds.reference_case(tok, case, "hello") == 2
    with pytest.raises(ValueError, match="differs"):
        ds.reference_case(tok, case, "other")
    tok.decode = lambda *args, **kw: "changed"
    with pytest.raises(ValueError, match="round-trip"):
        ds.reference_case(tok, case, "hello")
    with pytest.raises(ValueError, match="object"):
        ds.reference_case(tok, [{"tool_calls": [{"function": {"arguments": "[]"}}]}], "hello")


def test_full_verification_requires_matching_content(tmp_path, monkeypatch):
    cfg = load_config(CONFIG)
    model = model_config(cfg, ds.MODEL)
    model["path"] = str(tmp_path)
    manifest = tmp_path / "test.sha256"
    model["expected_sha256_file"] = str(manifest)
    (tmp_path / "inference").mkdir()
    text = dict(
        num_hidden_layers=1,
        compress_ratios=[0],
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        num_experts_per_tok=1,
        n_routed_experts=1,
        model_type="demo",
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": text, "quantization_config": {}})
    )
    ref = dict(
        n_layers=1,
        compress_ratios=[0],
        kv_source_layers=[],
        index_source_layers=[],
        n_activated_experts=1,
        n_routed_experts=1,
    )
    (tmp_path / "inference/config.json").write_text(json.dumps(ref))
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    manifest.write_text(hashlib.sha256(b"123").hexdigest() + "  demo.safetensors\n")
    monkeypatch.setattr(ds, "MANIFEST_SHA256", ds.sha256_file(manifest))
    for name in ("inventory", "estimate", "check_text"):
        monkeypatch.setattr(ds, name, lambda *args: {})
    assert not ds.inspect_release(cfg, 1, 1, False)["weights_verified"]
    with pytest.raises(ValueError, match="1 missing"):
        ds.inspect_release(cfg, 1, 1, True)
    shard = tmp_path / "demo.safetensors"
    shard.write_bytes(b"124")
    with pytest.raises(ValueError, match="verification failed"):
        ds.inspect_release(cfg, 1, 1, True)
    shard.write_bytes(b"123")
    verified = ds.inspect_release(cfg, 1, 1, True)
    assert verified["weights_verified"] and not verified["inference_verified"]
