"""Check greedy Qwen drafts on CPU against a full-prefix HF-layer reconstruction.

Transformers 5.27.0 does not execute Qwen3.5 MTP. This reference composes its
Qwen3_5DecoderLayer, Qwen3_5RMSNorm and Qwen3_5TextRotaryEmbedding per vLLM
v0.20.0 Qwen3_5MultiTokenPredictor and EagleProposer. It recomputes the whole
shifted sequence every step without any draft KV or Toboggan attention ops.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
)

from engine.cache.contiguous import SequenceCache
from engine.core.sequence import Batch
from engine.core.speculative import generate_speculative
from engine.loader.safetensors import load_qwen3_8
from engine.models.mtp import QwenMTP, load_mtp


@torch.inference_mode()
def reference(path: Path, draft: QwenMTP, ids: list[int], hidden: torch.Tensor, steps: int):
    raw = json.loads((path / "config.json").read_text())["text_config"]
    cfg = Qwen3_5TextConfig(**(raw | {"attn_implementation": "eager"}))
    layer = Qwen3_5DecoderLayer(cfg, cfg.layer_types.index("full_attention")).eval()
    layer.load_state_dict(draft.block.layers[0].state_dict(), strict=True)
    rotary = Qwen3_5TextRotaryEmbedding(cfg)
    model = draft.model

    def norm(x, name):
        op = Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        op.load_state_dict(getattr(draft.block, name).state_dict())
        return op(x)

    guesses, states = [], []
    for _ in range(steps):
        tokens = torch.tensor(ids[1:] + guesses)
        x = F.embedding(tokens, model.embed_tokens.weight)
        pair = torch.cat([norm(x, "pre_fc_norm_embedding"), norm(hidden, "pre_fc_norm_hidden")], -1)
        projected = F.linear(pair, draft.block.fc.weight)[None]
        n = len(tokens)
        pos = torch.arange(n)[None]
        mask = torch.full((1, 1, n, n), -torch.inf).triu_(1)
        output = layer(projected, rotary(projected, pos), attention_mask=mask, position_ids=pos)
        last = norm(output[0, -1:], "norm")
        states.append(last)
        token = int(F.linear(last, model.lm_head_weight).argmax())
        guesses.append(token)
        if token in model.cfg.eos_token_ids:
            break
        hidden = torch.cat([hidden, last])
    return guesses, states


@torch.inference_mode()
def check(path: Path, prompt: list[int]) -> dict:
    model, _ = load_qwen3_8(path, torch.float32)
    draft = load_mtp(path, model)
    cache = SequenceCache.for_model(model, len(prompt) + 3)
    hidden = model.forward(Batch.single(prompt, 0, True), cache, all_positions=True)
    first = int(model.logits(hidden[-1:]).argmax())
    ids = prompt + [first]
    expected, states = reference(path, draft, ids, hidden, 3)
    actual_states = []
    hook = draft.block.register_forward_hook(
        lambda module, args, output: actual_states.append(output)
    )
    try:
        proposed = draft.propose(ids, hidden, 3)
    finally:
        hook.remove()
    target = []
    next_id = first
    for _ in range(len(proposed)):
        if next_id in model.cfg.eos_token_ids:
            break
        output = model.forward(Batch.single([next_id], cache.num_tokens, False), cache)
        next_id = int(model.logits(output).argmax())
        target.append(next_id)
    overlap = list(zip(proposed, target, strict=False))
    accepted = next((i for i, (a, b) in enumerate(overlap) if a != b), len(overlap))
    pairs = list(zip(actual_states, states, strict=False))
    opts = dict(max_tokens=8, stop_ids=model.cfg.eos_token_ids)
    plain = generate_speculative(model, prompt, **opts)
    verified = generate_speculative(model, prompt, proposer=draft, draft_length=3, **opts)
    same = (plain.output_ids, plain.finish_reason) == (verified.output_ids, verified.finish_reason)
    return {
        "verified_output_ids": verified.output_ids,
        "finish_reason": verified.finish_reason,
        "matches_greedy": same,
        "dtype": "float32",
        "device": "cpu",
        "target_first": first,
        "draft": proposed,
        "hf_layer_recompute": expected,
        "target_continuation": target,
        "accepted_prefix": accepted,
        "max_abs_hidden_error": max((a - b).abs().max().item() for a, b in pairs),
        "passed": same
        and len(states) == len(actual_states)
        and proposed == expected
        and all(torch.allclose(a, b, atol=1e-4, rtol=1e-4) for a, b in pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve().is_relative_to(args.model_dir.expanduser().resolve()):
        parser.error("write reports outside the checkpoint directory")
    report = check(args.model_dir.expanduser(), [16, 11, 17, 11, 18, 11, 19, 11])
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
