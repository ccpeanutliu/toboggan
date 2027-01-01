"""Offline draft weight inventory. No tensor values are loaded or model code executed.

Qwen dense MTP layout from vLLM v0.20.0 model_executor/models/qwen3_5_mtp.py,
Qwen3.5-0.8B BF16 headers and Qwen3.8-27B index. See docs/m6-drafts.md.
"""

import argparse
import json
from pathlib import Path

from safetensors import SafetensorError, safe_open


def _read(path):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate JSON key")
        return obj

    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    return result


def _inventory(root):
    index = root / "model.safetensors.index.json"
    mapping = {}
    if index.exists():
        mapping = _read(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty or invalid weight_map")
        for key, name in mapping.items():
            if (
                not key
                or not isinstance(name, str)
                or Path(name).name != name
                or "\\" in name
                or not name.endswith(".safetensors")
            ):
                raise ValueError("invalid shard name or tensor id")
    files = {p.name for p in root.glob("*.safetensors")}
    expected = set(mapping.values())
    if mapping and files - expected:
        raise ValueError("unindexed safetensors file")
    headers = {}
    for name in sorted(files):
        with safe_open(root / name, framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
            if mapping and keys != {k for k, v in mapping.items() if v == name}:
                raise ValueError("index and shard tensor names disagree")
            for key in keys:
                if key in headers:
                    raise ValueError("duplicate tensor across shards")
                entry = shard.get_slice(key)
                headers[key] = (entry.get_shape(), entry.get_dtype())
    return (
        {
            "indexed": bool(mapping),
            "shards_read": len(files),
            "missing_shards": len(expected - files),
            "tensor_count": len(mapping or headers),
            "headers_read": len(headers),
        },
        set(mapping or headers),
        headers,
    )


def _qwen_shapes(cfg):
    dims = [
        cfg.get(name)
        for name in (
            "hidden_size",
            "intermediate_size",
            "head_dim",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
        )
    ]
    if not all(type(d) is int and d > 0 for d in dims):
        raise ValueError("Qwen dimensions must be positive integers")
    h, mlp, d, heads, kv_heads, vocab = dims
    q, k = heads * d, kv_heads * d
    if heads % kv_heads:
        raise ValueError("invalid Qwen attention heads")
    # Q is gated, hence two projections per query head.
    layer = {
        "self_attn.q_proj": [2 * q, h],
        "self_attn.k_proj": [k, h],
        "self_attn.v_proj": [k, h],
        "self_attn.o_proj": [h, q],
        "self_attn.q_norm": [d],
        "self_attn.k_norm": [d],
        "mlp.up_proj": [mlp, h],
        "mlp.gate_proj": [mlp, h],
        "mlp.down_proj": [h, mlp],
        "input_layernorm": [h],
        "post_attention_layernorm": [h],
    }
    expected = {f"mtp.layers.0.{name}.weight": shape for name, shape in layer.items()}
    expected.update(
        {
            "mtp.pre_fc_norm_embedding.weight": [h],
            "mtp.pre_fc_norm_hidden.weight": [h],
            "mtp.fc.weight": [h, 2 * h],
            "mtp.norm.weight": [h],
            "model.language_model.embed_tokens.weight": [vocab, h],
        }
    )
    if not cfg["tie_word_embeddings"]:
        expected["lm_head.weight"] = [vocab, h]
    return expected


def probe(root: Path) -> dict:
    config = _read(root / "config.json")
    cfg = config.get("text_config", config)
    if not isinstance(cfg, dict):
        raise ValueError("invalid text config")
    info, names, headers = _inventory(root)
    mtp = sorted(k for k in names if k.startswith("mtp."))
    result = {
        "model_type": config.get("model_type"),
        "inventory": info,
        "declared_mtp_layers": cfg.get("mtp_num_hidden_layers"),
        "mtp_keys": mtp,
        "mtp_headers_read": sum(k in headers for k in mtp),
        "runtime_verified": False,
        "status": "unsupported_layout",
    }
    if config.get("model_type") == "muse_glimmer":
        result["status"] = "separate_assistant_required"
        result["assistant_repo"] = "meta-models/Muse-Glimmer-1.5-30B-assistant"
        return result
    if config.get("model_type") != "qwen3_5" or cfg.get("model_type") != "qwen3_5_text":
        return result
    if (
        type(cfg.get("mtp_num_hidden_layers")) is not int
        or cfg["mtp_num_hidden_layers"] != 1
        or cfg.get("mtp_use_dedicated_embeddings") is not False
        or type(cfg.get("tie_word_embeddings")) is not bool
        or cfg.get("dtype", config.get("dtype")) != "bfloat16"
        or cfg.get("attn_output_gate") is not True
        or cfg.get("attention_bias") is not False
    ):
        return result
    expected = _qwen_shapes(cfg)
    missing = sorted(expected.keys() - names)
    extra = sorted(set(mtp) - expected.keys())
    mismatched = sorted(
        k for k, s in expected.items() if k in headers and headers[k] != (s, "BF16")
    )
    result.update(missing_keys=missing, unexpected_mtp_keys=extra, incompatible_headers=mismatched)
    if not names:
        result["status"] = "config_only"
    elif missing or extra or mismatched:
        result["status"] = "incompatible_inventory"
    elif info["missing_shards"]:
        result["status"] = "index_only" if not headers else "partial_inventory"
    else:
        result["status"] = "draft_headers_match"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = probe(args.model_dir.expanduser())
    except (OSError, ValueError, SafetensorError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
