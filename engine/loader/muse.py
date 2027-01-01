"""Strict text-only Muse loader. No remote code, HF forward or vision allocation.

Shape reference: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py
(MuseGlimmerForConditionalGeneration), release 4bc2b405 and its four-layer proxy.
Physical release hashes are checked separately by tools.muse_preflight.
"""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
)

# (video, image) placeholders in the pinned config and its tiny mapping.
MUSE_MEDIA_IDS = {256: (254, 255), 202048: (200091, 200092)}

_TEXT = "model.language_model."
_VISION = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
_DTYPES = {torch.float32: "F32", torch.bfloat16: "BF16"}


@dataclass(frozen=True)
class MuseWeights:
    cfg: MuseGlimmerTextConfig
    state: dict[str, torch.Tensor]
    ignored: int


def _unique(pairs: list) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate key: {name}")
        result[name] = value
    return result


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"invalid JSON object: {path.name}")
    return data


def _config(path: Path) -> MuseGlimmerConfig:
    raw = _read(path / "config.json")
    if (
        raw.get("model_type") != "muse_glimmer"
        or raw.get("architectures") != ["MuseGlimmerForConditionalGeneration"]
        or not isinstance(raw.get("text_config"), dict)
        or raw["text_config"].get("model_type") != "muse_glimmer_text"
        or not isinstance(raw.get("vision_config"), dict)
        or raw["vision_config"].get("model_type") != "muse_glimmer_vision"
        or raw.get("dtype") not in ("float32", "bfloat16")
        or "quantization_config" in raw
    ):
        raise ValueError("expected a Muse Glimmer FP32 or BF16 configuration")
    config = MuseGlimmerConfig.from_dict(raw)
    cfg = config.text_config
    if MUSE_MEDIA_IDS.get(cfg.vocab_size) != (raw.get("video_token_id"), raw.get("image_token_id")):
        raise ValueError("unexpected Muse media token IDs")
    blocks = cfg.num_hidden_layers // 4
    if (
        cfg.num_hidden_layers not in (4, 52)
        or cfg.layer_types != (["sliding_attention"] * 3 + ["full_attention"]) * blocks
        or cfg.layer_rope_theta != ([500000.0] * 3 + [0]) * blocks
        or cfg.sliding_window != 2048
        or cfg.num_key_value_heads != 2
        or cfg.num_attention_heads % cfg.num_key_value_heads
        or cfg.tie_word_embeddings
        or cfg.attention_bias
        or cfg.hidden_activation != "silu"
        or cfg.rope_parameters != {"rope_type": "default", "rope_theta": 500000.0}
    ):
        raise ValueError("unsupported Muse Glimmer text architecture")
    return config


def _files(path: Path) -> dict[str, set[str] | None]:
    index = path / "model.safetensors.index.json"
    files = {}
    if index.exists():
        mapping = _read(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("invalid Muse weight_map")
        for key, name in mapping.items():
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError(f"invalid shard name: {name!r}")
            files.setdefault(name, set()).add(key)
    else:
        files["model.safetensors"] = None
    actual = {p.name for p in path.glob("*.safetensors") if p.is_file()}
    if files.keys() != actual:
        raise ValueError(f"missing or extra Muse shards: {sorted(files.keys() ^ actual)}")
    return files


def load_muse(
    path: Path, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu"
) -> MuseWeights:
    """Validate the complete inventory before moving any weights to the target device."""
    if dtype not in _DTYPES:
        raise ValueError("Muse supports only float32 and bfloat16")
    path = Path(path)
    try:
        config = _config(path)
        files = _files(path)
        with torch.device("meta"):
            reference = MuseGlimmerForConditionalGeneration(config).state_dict()
        required = {key for key in reference if key.startswith(_TEXT) or key == "lm_head.weight"}
        with ExitStack() as stack:
            sources = {}
            for filename, expected in files.items():
                shard = stack.enter_context(
                    safe_open(path / filename, framework="pt", device="cpu")
                )
                if expected is not None and set(shard.keys()) != expected:
                    raise ValueError(f"index and shard keys differ: {filename}")
                for key in shard.keys():
                    if (
                        key in sources
                        or key not in reference
                        or not (key in required or key.startswith(_VISION))
                    ):
                        raise ValueError(f"unexpected or duplicate Muse weight: {key}")
                    tensor = shard.get_slice(key)
                    if (
                        tensor.get_dtype() != _DTYPES[config.dtype]
                        or tuple(tensor.get_shape()) != reference[key].shape
                    ):
                        raise ValueError(f"invalid Muse weight dtype or shape: {key}")
                    sources[key] = shard
            if missing := required - sources.keys():
                raise ValueError(f"missing Muse weights: {sorted(missing)[:3]}")
            state = {
                key.removeprefix(_TEXT): sources[key].get_tensor(key).to(device=device, dtype=dtype)
                for key in sorted(required)
            }
    except (OSError, SafetensorError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"invalid Muse checkpoint: {exc}") from exc
    return MuseWeights(config.text_config, state, len(sources) - len(state))
