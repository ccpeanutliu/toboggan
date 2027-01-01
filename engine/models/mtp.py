"""Single-request greedy drafts for dense Qwen3.5/3.8 with one shared-embedding MTP layer.

Algorithm references (vLLM v0.20.0): model_executor/models/qwen3_5_mtp.py
Qwen3_5MultiTokenPredictor.forward and v1/spec_decode/eagle.py
set_inputs_first_pass / propose. Shift IDs left one position, keep target hidden
states and RoPE positions fixed. Subsequent guesses feed back the draft's own
normalized output and advance its private KV by one. We rebuild the draft KV
for each proposal, so rejected or concurrent branches cannot alias each other.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from engine.cache.contiguous import SequenceCache
from engine.cache.spec import CacheSpec
from engine.models.config import Qwen3_8Config
from engine.models.layers.common import Weight
from engine.models.qwen3_8 import DecoderLayer, Qwen3_8ForCausalLM, RMSNorm


class _DraftBlock(nn.Module):
    def __init__(self, target: Qwen3_8ForCausalLM):
        super().__init__()
        cfg, kernels = target.cfg, target.K
        h = cfg.hidden_size
        self.pre_fc_norm_embedding = RMSNorm(h, cfg.rms_norm_eps, kernels)
        self.pre_fc_norm_hidden = RMSNorm(h, cfg.rms_norm_eps, kernels)
        self.fc = Weight(h, 2 * h)
        # MTP always uses full attention, even if layer 0 of the target uses GDN.
        full = replace(cfg, layer_types=("full_attention",), num_hidden_layers=1)
        self.layers = nn.ModuleList([DecoderLayer(full, 0, kernels)])
        self.norm = RMSNorm(h, cfg.rms_norm_eps, kernels)

    def forward(self, embedding, hidden, cos, sin, cache):
        x = torch.cat((self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(hidden)), -1)
        x = F.linear(x, self.fc.weight)
        n = x.shape[0]
        x = self.layers[0](x, [(0, n)], cos, sin, cache, cache.num_tokens == 0)
        cache.forward_done([n])
        return self.norm(x[-1:])


class QwenMTP:
    def __init__(self, model: Qwen3_8ForCausalLM, block: _DraftBlock):
        self.model = model
        self.block = block
        self.spec = CacheSpec(
            [0], model.cfg.num_key_value_heads, model.cfg.head_dim, model.dtype, []
        )

    @torch.inference_mode()
    def propose(self, ids: Sequence[int], hidden: torch.Tensor, max_tokens: int) -> list[int]:
        """ids includes one newly selected token. hidden is post-norm for ids[:-1].

        Returns guesses only. The caller verifies every token and enforces EOS,
        stop conditions and budget before exposing any output.
        """
        model = self.model
        n = len(ids) - 1
        if type(max_tokens) is not int or not 0 <= max_tokens <= 3:
            raise ValueError("MTP proposes 0..3 tokens")
        if n < 1 or any(type(t) is not int or not 0 <= t < model.cfg.vocab_size for t in ids):
            raise ValueError("expected valid target token IDs and one newly selected token")
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.shape != (n, model.cfg.hidden_size)
            or hidden.dtype != model.dtype
            or hidden.device != model.device
        ):
            raise ValueError("expected post-norm target hidden states for ids[:-1]")
        if not max_tokens:
            return []
        cache = SequenceCache(self.spec, n + max_tokens - 1, model.device)
        guesses = []
        shifted = ids[1:]
        for _ in range(max_tokens):
            tokens = torch.tensor(shifted, device=model.device, dtype=torch.long)
            pos = torch.arange(
                cache.num_tokens, cache.num_tokens + len(shifted), device=model.device
            )
            cos, sin = model.K.rope_cos_sin(pos, model.inv_freq, model.dtype)
            hidden = self.block(model.embed_tokens(tokens), hidden, cos, sin, cache)
            token = int(model.logits(hidden).float().argmax(-1).item())
            guesses.append(token)
            if token in model.cfg.eos_token_ids:
                break
            shifted = [token]
        return guesses


def _read_json(path):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def load_mtp(path: str | Path, model: Qwen3_8ForCausalLM) -> QwenMTP:
    """Read only the BF16 mtp.* tensors from the target's own local checkpoint."""
    path = Path(path)
    config = _read_json(path / "config.json")
    text = config.get("text_config")
    if (
        not isinstance(model, Qwen3_8ForCausalLM)
        or config.get("model_type") != "qwen3_5"
        or not isinstance(text, dict)
        or text.get("model_type") != "qwen3_5_text"
        or type(text.get("mtp_num_hidden_layers")) is not int
        or text["mtp_num_hidden_layers"] != 1
        or text.get("mtp_use_dedicated_embeddings") is not False
        or text.get("attn_output_gate") is not True
        or text.get("dtype", config.get("dtype")) != "bfloat16"
        or model.dtype not in (torch.float32, torch.bfloat16)
        or Qwen3_8Config.from_dir(path) != model.cfg
    ):
        raise ValueError(
            "expected matching dense Qwen checkpoint with one shared-embedding MTP layer"
        )
    with torch.device("meta"):
        block = _DraftBlock(model)
    expected = dict(block.named_parameters())
    index = path / "model.safetensors.index.json"
    files = {p.name for p in path.glob("*.safetensors")}
    if index.exists():
        mapping = _read_json(index).get("weight_map")
        if (
            not isinstance(mapping, dict)
            or not all(isinstance(v, str) for v in mapping.values())
            or set(mapping.values()) != files
        ):
            raise ValueError("invalid MTP shard list")
    elif files != {"model.safetensors"}:
        raise ValueError("expected a single model.safetensors without an index")
    else:
        mapping = None

    state = {}
    for name in sorted(files):
        with safe_open(path / name, framework="pt", device="cpu") as shard:
            if mapping is not None and set(shard.keys()) != {
                k for k, v in mapping.items() if v == name
            }:
                raise ValueError("MTP index and file disagree")
            for key in shard.keys():
                if not key.startswith("mtp."):
                    continue
                param = key.removeprefix("mtp.")
                if param not in expected or param in state:
                    raise ValueError(f"unexpected or duplicate MTP key {key}")
                header = shard.get_slice(key)
                if (
                    tuple(header.get_shape()) != expected[param].shape
                    or header.get_dtype() != "BF16"
                ):
                    raise ValueError(f"invalid MTP shape or dtype for {key}")
                state[param] = shard.get_tensor(key).to(model.device, model.dtype)
    if expected.keys() != state.keys():
        raise ValueError(f"missing MTP keys: {sorted(expected.keys() - state.keys())}")
    block.load_state_dict(state, strict=True, assign=True)
    return QwenMTP(model, block.eval())
