"""Tiny-config 模型：和真實 checkpoint 同架構、縮小維度、隨機權重，CPU 上幾秒就能跑。

config 的 key 取自 2026-12-09 讀到的 Hugging Face config.json：
  - Qwen/Qwen3.8-27B   （model_type qwen3_5，transformers_version 5.8.0.dev0）
  - Qwen/Qwen4-35B-A3B （model_type qwen4_moe，transformers_version 5.26.0.dev0）
只改了維度、層數、vocab 與 token id；其餘 key 與值照抄，確保真實 config 有的 key 在這裡也會被讀到。
"""

from __future__ import annotations

from pathlib import Path

import torch

VOCAB_SIZE = 512
# 特殊 token 與 added token 放在 vocab 尾端，和真實 tokenizer 的配置方式相同
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
]
EOS_ID = VOCAB_SIZE - len(SPECIAL_TOKENS)  # <|endoftext|>
IM_END_ID = EOS_ID + 2

CHAT_TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n# Tools\n{{ tools | tojson }}<|im_end|>\n{%- endif %}"
    "{%- if reasoning_effort is defined %}<|im_start|>system\nReasoning effort is set to "
    "{{ reasoning_effort }}.<|im_end|>\n{%- endif %}"
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{%- if m.tool_calls %}<tool_call>{{ m.tool_calls | tojson }}</tool_call>{%- endif %}"
    "<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
    "{%- else %}<think>\n{%- endif %}{%- endif %}"
)

_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [2, 1, 1],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}

_VISION = {
    "deepstack_visual_indexes": [],
    "depth": 1,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 32,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 64,
    "num_heads": 2,
    "num_position_embeddings": 16,
    "out_hidden_size": 64,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}

_VLM_TOKENS = {
    "image_token_id": 400,
    "video_token_id": 401,
    "vision_start_token_id": 402,
    "vision_end_token_id": 403,
    "language_model_only": False,
    "tie_word_embeddings": False,
}


def _layer_types(blocks: int) -> list[str]:
    return (["linear_attention"] * 3 + ["full_attention"]) * blocks


def qwen3_8_text_config() -> dict:
    return {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": EOS_ID,
        "eos_token_id": EOS_ID,
        "dtype": "bfloat16",
        "full_attention_interval": 4,
        "head_dim": 16,
        "hidden_act": "silu",
        "hidden_size": 64,
        "initializer_range": 0.02,
        "intermediate_size": 128,
        "layer_types": _layer_types(2),
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 12,
        "linear_value_head_dim": 8,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 16384,
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 6,
        "num_hidden_layers": 8,
        "num_key_value_heads": 2,
        "output_gate_type": "swish",
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": dict(_ROPE),
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": VOCAB_SIZE,
    }


def qwen4_text_config() -> dict:
    return {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": EOS_ID,
        "dtype": "bfloat16",
        "eos_token_id": EOS_ID,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 16,
        "head_dim": 16,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 64,
        "indexer_budget": 32,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 8,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": _layer_types(2),
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_value_head_dim": 8,
        "make_ngram_vocab_size_divisible_by": 64,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 16384,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 32,
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "ngram_vocab_size_base": 500,
        "num_attention_heads": 4,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 8,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 64,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": dict(_ROPE),
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 32,
        "split_ngram_parts": 4,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": VOCAB_SIZE,
    }


def build_tokenizer(corpus: list[str]):
    """在給定文字上訓練一個小 BPE tokenizer，包成 HF fast tokenizer 並附上 ChatML 風格的 chat template。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE - len(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer)
    # 補到固定大小，讓特殊 token 的 id 落在預期位置
    filler = [
        f"<|filler_{i}|>" for i in range(VOCAB_SIZE - len(SPECIAL_TOKENS) - tok.get_vocab_size())
    ]
    tok.add_tokens(filler)
    # 和 Qwen3.5 的 tokenizer 相同：<|...|> 是 special token；<think>、<tool_call> 是一般的 added token
    # （detokenize 時 skip_special_tokens 不會拿掉它們，reasoning 與 tool parser 才看得到）
    tok.add_special_tokens(SPECIAL_TOKENS[:3])
    tok.add_tokens(SPECIAL_TOKENS[3:])
    assert tok.token_to_id("<|endoftext|>") == EOS_ID, tok.token_to_id("<|endoftext|>")
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        chat_template=CHAT_TEMPLATE,
    )


def _corpus() -> list[str]:
    from tools.golden.prompts import PROMPTS

    texts = []
    for p in PROMPTS:
        if p.text:
            texts.append(p.text)
        for m in p.messages or ():
            texts.append(str(m.get("content", "")))
    return texts


def save_tiny(kind: str, out_dir: Path, seed: int = 0, tie: bool = False) -> Path:
    """建立並存下一個 tiny checkpoint（含 vision encoder、tokenizer、generation_config）。

    tie=True 時 lm_head 與 embed_tokens 共用權重，和 Qwen3.5-0.8B 相同（27B 不共用）。
    """
    from transformers import GenerationConfig

    torch.manual_seed(seed)
    if kind == "qwen3_8":
        from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        config = Qwen3_5Config(
            text_config=qwen3_8_text_config() | {"tie_word_embeddings": tie},
            vision_config=_VISION | {"model_type": "qwen3_5"},
            **(_VLM_TOKENS | {"tie_word_embeddings": tie}),
        )
        model = Qwen3_5ForConditionalGeneration(config)
    elif kind == "qwen4":
        from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

        config = Qwen4MoeConfig(
            text_config=qwen4_text_config(),
            vision_config=_VISION | {"model_type": "qwen4_moe_vision"},
            **_VLM_TOKENS,
        )
        model = Qwen4MoeForConditionalGeneration(config)
    else:
        raise ValueError(kind)
    # 隨機初始化的 RMSNorm weight 是 0，輸出太規律；加一點雜訊讓各層的數值有差異
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.add_(torch.randn_like(p) * 0.05)
    model = model.float().eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    GenerationConfig(
        bos_token_id=EOS_ID,
        do_sample=True,
        eos_token_id=[IM_END_ID, EOS_ID],
        pad_token_id=EOS_ID,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
    ).save_pretrained(out_dir)
    build_tokenizer(_corpus()).save_pretrained(out_dir)
    return out_dir


def build_tiny_muse(seed: int = 0):
    """Muse Glimmer 1.5 at 4bc2b405, transformers 5.27.0, deterministic FP32 CPU.

    Preserve the real 2048-token window, grouped KV, 3:1 layer pattern, RoPE,
    gating, final logit scaling and softcap. Use a non-square Q projection as
    in the release. The vision branch exists only to test text-only loading.
    """
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    config = MuseGlimmerConfig(
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [500000.0] * 3 + [0],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "max_position_embeddings": 8192,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 2,
        },
        architectures=["MuseGlimmerForConditionalGeneration"],
        dtype="float32",
        image_token_id=255,
        video_token_id=254,
        out_hidden_size=128,
        projector_hidden_size=32,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = MuseGlimmerForConditionalGeneration(config)
        # Non-constant norm scales expose omitted or misplaced normalizations.
        for param in model.model.language_model.parameters():
            if param.ndim == 1:
                param.add_(torch.randn_like(param) * 0.05)
    model.generation_config.eos_token_id = [2, 3]
    return model.float().eval()
