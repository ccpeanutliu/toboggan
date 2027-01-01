"""Build the CPU-only tiny Muse reference, never a 30B acceptance result.

Reference: transformers 5.27.0, models/muse_glimmer/modeling_muse_glimmer.py
(MuseGlimmerForConditionalGeneration). Capture raw layer outputs with hooks:
the last HF hidden state already includes the final norm.
"""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

from tests.support.tiny import build_tiny_muse
from tools.common.version import sha256_file
from tools.golden.muse_prompts import CASE_IDS, TINY_SHA256, tiny_cases
from tools.muse_preflight import MANIFEST_SHA256, REVISION

SEED = 0
MAX_NEW_TOKENS = 256
FP32_LIMIT = 1e-5


def _capture(model, ids: torch.Tensor, *, use_cache: bool, cache=None):
    text = model.model.language_model
    modules = {"embed": text.embed_tokens}
    modules.update({f"layer.{i}": layer for i, layer in enumerate(text.layers)})
    modules["final"] = text.norm
    states = {}

    def hook(name):
        def capture(_module, _args, result):
            states[name] = result[0]

        return capture

    with ExitStack() as stack:
        for name, module in modules.items():
            stack.callback(module.register_forward_hook(hook(name)).remove)
        out = model(input_ids=ids[None], use_cache=use_cache, cache=cache)
    if states.keys() != modules.keys():
        raise ValueError("incomplete Muse activation capture")
    states["logits"] = out.logits[0]
    return states, out.cache


def _compare(full, prompt, step) -> dict:
    """Check every position against an independent, uncached forward."""
    errors = {}
    for key, ref in full.items():
        actual = torch.cat([prompt[key], step[key]], dim=0)
        diff = (actual - ref).float()
        rel = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
        # A long prompt must not dilute an error restricted to the cached step.
        last = (diff[-1].norm() / ref[-1].float().norm().clamp_min(1e-12)).item()
        if not all(math.isfinite(x) and x <= FP32_LIMIT for x in (rel, last)):
            raise ValueError(f"{key}: cached vs full FP32 relative L2 {rel}, last {last}")
        errors[key] = {
            "relative_l2": rel,
            "step_relative_l2": last,
            "max_abs": diff.abs().max().item(),
        }
    cached = torch.cat([prompt["logits"][-1:], step["logits"]])
    if not torch.equal(cached.argmax(-1), full["logits"][-2:].argmax(-1)):
        raise ValueError("cached vs full greedy token mismatch")
    return errors


@torch.inference_mode()
def golden_case(model, ids: list[int], max_new_tokens: int = MAX_NEW_TOKENS):
    """Check the prefill + first cached step, then run greedy until EOS/EOT or the cap."""
    if not ids or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError("invalid prompt or token budget")
    tokens = torch.tensor(ids, dtype=torch.long)
    prompt, cache = _capture(model, tokens, use_cache=True)
    first = prompt["logits"][-1].argmax().view(1)
    step, cache = _capture(model, first, use_cache=True, cache=cache)
    full, _ = _capture(model, torch.cat([tokens, first]), use_cache=False)
    errors = _compare(full, prompt, step)

    outputs = [int(first.item())]
    logits = step["logits"][-1]
    stops = model.generation_config.eos_token_id
    while len(outputs) < max_new_tokens and outputs[-1] not in stops:
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite Muse decode logits")
        token = logits.argmax().view(1, 1)
        outputs.append(int(token.item()))
        if len(outputs) < max_new_tokens and outputs[-1] not in stops:
            out = model(input_ids=token, use_cache=True, cache=cache)
            cache, logits = out.cache, out.logits[0, -1]
    return dict(prompt, input_ids=tokens, output_ids=torch.tensor(outputs)), errors


def generate(root: Path, output: Path) -> dict:
    """Write one case at a time. Only the final manifest marks a complete run."""
    if output.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("separate the input snapshot and golden output directories")
    cases = tiny_cases(root)
    if tuple(cases) != CASE_IDS or len(cases) != 20:
        raise ValueError("expected the 20 frozen Muse cases in order")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    manifest.write_text('{"complete": false}\n')
    model = build_tiny_muse(SEED)
    weights = output / "model"
    weights.mkdir(exist_ok=True)
    model.config.to_json_file(weights / "config.json")
    model.generation_config.to_json_file(weights / "generation_config.json")
    save_file(model.state_dict(), weights / "model.safetensors")

    records = {}
    for name, ids in cases.items():
        tensors, errors = golden_case(model, ids, MAX_NEW_TOKENS)
        path = output / f"{name}.safetensors"
        save_file(tensors, path)
        records[name] = {
            "sha256": sha256_file(path),
            "prompt_tokens": len(ids),
            "generated_tokens": tensors["output_ids"].numel(),
            "cached_vs_full": errors,
        }
    report = {
        "complete": True,
        "scope": "tiny_muse_cpu_fp32",
        "revision": REVISION,
        "manifest_sha256": MANIFEST_SHA256,
        "case_set_sha256": TINY_SHA256,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "stop_ids": model.generation_config.eos_token_id,
        "model": {
            name: sha256_file(weights / name)
            for name in ("config.json", "generation_config.json", "model.safetensors")
        },
        "cases": records,
    }
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = generate(args.model_dir, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Tiny Muse CPU FP32: {len(report['cases'])}/20, {sha256_file(args.output / 'manifest.json')}"
    )


if __name__ == "__main__":
    main()
