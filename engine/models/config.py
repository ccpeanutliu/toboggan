"""讀 Qwen3.5 / Qwen3.8（model_type qwen3_5）的 config.json。

config.json 可能是 VLM 的格式（文字部分在 `text_config` 裡）或純文字格式。只接受認得的 key：
新的 checkpoint 多了一個會改變計算的設定時，要在這裡停下來，不能默默算錯。

有幾個 key HF transformers 5.27.0 的 modeling 完全沒讀，這裡也照 HF 的行為處理，但限制它們的值，
遇到不同的值就停下來（見 `_CHECKED`）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TEXT_MODEL_TYPES = ("qwen3_5_text",)
TOP_MODEL_TYPES = ("qwen3_5", "qwen3_5_text")

# 讀進來、會影響計算的 key
_USED = {
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "rms_norm_eps",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "rope_parameters",
    "tie_word_embeddings",
    "hidden_act",
    "attention_bias",
    "eos_token_id",
}
# HF 沒有讀，或只在訓練、多模態、MTP 用到；值必須符合這裡寫的，否則停下來
_CHECKED = {
    "attn_output_gate": (True,),  # HF 一律有 gate
    "mamba_ssm_dtype": ("float32",),  # recurrent state 用 fp32
    "mlp_only_layers": ([],),
    "full_attention_interval": None,  # 由 layer_types 決定，這裡只檢查一致
    "partial_rotary_factor": None,  # 由 rope_parameters 決定，這裡只檢查一致
    # 指 GDN 輸出的 gated norm 用 silu（swish）；HF 把它寫死在 Qwen3_5RMSNormGated。
    # attention 的 gate 是另一回事，HF 一律用 sigmoid。見 docs/open-questions.md。
    "output_gate_type": ("swish",),
}
# 不影響推論的 key
_IGNORED = {
    "model_type",
    "dtype",
    "torch_dtype",
    "initializer_range",
    "attention_dropout",
    "use_cache",
    "max_position_embeddings",
    "bos_token_id",
    "pad_token_id",
    "mtp_num_hidden_layers",  # MTP 是 M6
    "mtp_use_dedicated_embeddings",
    "transformers_version",
    "architectures",
}


# HF transformers 5.27.0 `Qwen3_5TextConfig` 在 config.json 沒寫時用的值
HF_DEFAULT_PARTIAL_ROTARY_FACTOR = 0.25
HF_DEFAULT_HEAD_DIM = 256
# 這些沒有寫就停下來：HF 雖然也有預設值，但那是某個特定尺寸的模型，套到別的 checkpoint 上一定是錯的
_REQUIRED = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "rms_norm_eps",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "rope_parameters",
)


class ModelConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Qwen3_8Config:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    layer_types: tuple[str, ...]
    conv_kernel_size: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    rope_theta: float
    partial_rotary_factor: float
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]
    max_position_embeddings: int | None = None  # 不影響計算；server 拿來當 max_model_len 的預設值

    @property
    def linear_key_dim(self) -> int:
        return self.linear_key_head_dim * self.linear_num_key_heads

    @property
    def linear_value_dim(self) -> int:
        return self.linear_value_head_dim * self.linear_num_value_heads

    @property
    def conv_dim(self) -> int:
        return self.linear_key_dim * 2 + self.linear_value_dim

    @property
    def gdn_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @classmethod
    def from_dir(cls, path: str | Path) -> Qwen3_8Config:
        path = Path(path)
        raw = json.loads((path / "config.json").read_text())
        return cls.from_dict(raw, _generation_eos(path))

    @classmethod
    def from_dict(cls, raw: dict, generation_eos: tuple[int, ...] | None = None) -> Qwen3_8Config:
        if raw.get("model_type") not in TOP_MODEL_TYPES:
            raise ModelConfigError(
                f"model_type 是 {raw.get('model_type')!r}，這個實作只支援 {TOP_MODEL_TYPES}"
            )
        text = raw.get("text_config", raw)
        if text is not raw and text.get("model_type") not in TEXT_MODEL_TYPES:
            raise ModelConfigError(f"text_config 的 model_type 是 {text.get('model_type')!r}")
        unknown = sorted(set(text) - _USED - set(_CHECKED) - _IGNORED - {"text_config"})
        if text is raw:
            unknown = [k for k in unknown if k not in ("vision_config",)]
        if unknown:
            raise ModelConfigError(f"config 有不認得的 key，可能改變計算方式：{unknown}")
        for key, allowed in _CHECKED.items():
            if allowed is not None and key in text and text[key] not in allowed:
                raise ModelConfigError(f"{key} = {text[key]!r}，這個實作只支援 {allowed}")

        missing = sorted(k for k in _REQUIRED if k not in text)
        if missing:
            raise ModelConfigError(f"config 缺少這些 key：{missing}")
        rope = text["rope_parameters"]
        if rope.get("rope_type", "default") != "default":
            raise ModelConfigError(f"rope_type {rope.get('rope_type')!r} 不支援")
        # 沒寫時的預設值照 HF 的 Qwen3_5TextConfig（__post_init__ 的 setdefault，0.25），不是一般 RoPE 的 1.0
        partial = float(
            rope.get(
                "partial_rotary_factor",
                text.get("partial_rotary_factor", HF_DEFAULT_PARTIAL_ROTARY_FACTOR),
            )
        )
        if "partial_rotary_factor" in text and float(text["partial_rotary_factor"]) != partial:
            raise ModelConfigError("partial_rotary_factor 和 rope_parameters 裡的值不一致")
        if text.get("hidden_act", "silu") != "silu":
            raise ModelConfigError(f"hidden_act {text.get('hidden_act')!r} 不支援")
        if text.get("attention_bias", False):
            raise ModelConfigError("attention_bias = true 不支援")

        layer_types = tuple(text["layer_types"])
        if len(layer_types) != text["num_hidden_layers"]:
            raise ModelConfigError("layer_types 的長度和 num_hidden_layers 不一致")
        if set(layer_types) - {"linear_attention", "full_attention"}:
            raise ModelConfigError(f"layer_types 有不認得的值：{sorted(set(layer_types))}")
        interval = text.get("full_attention_interval")
        if interval:
            expected = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(len(layer_types))
            )
            if expected != layer_types:
                raise ModelConfigError("layer_types 和 full_attention_interval 不一致")

        # 兩層 config 都可能寫 tie_word_embeddings；HF 的 AutoModelForCausalLM 用的是 text_config 的值
        tie = bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))
        if "tie_word_embeddings" in raw and bool(raw["tie_word_embeddings"]) != tie:
            raise ModelConfigError("外層與 text_config 的 tie_word_embeddings 不一致")

        eos = text.get("eos_token_id")
        eos_ids = tuple(eos) if isinstance(eos, list) else ((eos,) if eos is not None else ())
        if generation_eos:
            eos_ids = generation_eos

        cfg = cls(
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            num_hidden_layers=text["num_hidden_layers"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text.get("head_dim", HF_DEFAULT_HEAD_DIM),  # HF 的預設值，不是 hidden // heads
            vocab_size=text["vocab_size"],
            rms_norm_eps=float(text["rms_norm_eps"]),
            layer_types=layer_types,
            conv_kernel_size=text["linear_conv_kernel_dim"],
            linear_key_head_dim=text["linear_key_head_dim"],
            linear_value_head_dim=text["linear_value_head_dim"],
            linear_num_key_heads=text["linear_num_key_heads"],
            linear_num_value_heads=text["linear_num_value_heads"],
            rope_theta=float(rope["rope_theta"]),
            partial_rotary_factor=partial,
            tie_word_embeddings=tie,
            eos_token_ids=eos_ids,
            max_position_embeddings=text.get("max_position_embeddings"),
        )
        if cfg.num_attention_heads % cfg.num_key_value_heads:
            raise ModelConfigError("num_attention_heads 不是 num_key_value_heads 的倍數")
        if cfg.linear_num_value_heads % cfg.linear_num_key_heads:
            raise ModelConfigError("linear_num_value_heads 不是 linear_num_key_heads 的倍數")
        return cfg


def _generation_eos(path: Path) -> tuple[int, ...] | None:
    """generation_config.json 的 eos 優先（HF generate 的行為）；沒有這個檔就用 config.json 的。"""
    gen = path / "generation_config.json"
    if not gen.is_file():
        return None
    eos = json.loads(gen.read_text()).get("eos_token_id")
    if eos is None:
        return None
    return tuple(eos) if isinstance(eos, list) else (eos,)
