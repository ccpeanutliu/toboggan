"""Compare M5-Muse-B tiny CPU FP32 captures and greedy outputs to the Muse text engine."""

import argparse
import json
import math
from pathlib import Path

import torch
import transformers
from safetensors import SafetensorError
from safetensors.torch import load_file

from engine.cache.contiguous import SequenceCache
from engine.cache.muse import MuseCacheManager
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tools.common.version import read_version, sha256_file
from tools.golden.muse import FP32_LIMIT, MAX_NEW_TOKENS, SEED
from tools.golden.muse_prompts import CASE_IDS, TINY_SHA256, TOKEN_COUNTS, _verify
from tools.muse_preflight import MANIFEST_SHA256, REVISION

_STATES = ("embed", "layer.0", "layer.1", "layer.2", "layer.3", "final", "logits")
_MODEL_FILES = {"config.json", "generation_config.json", "model.safetensors"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _read_case(root: Path, name: str, record: dict) -> dict:
    path = root / f"{name}.safetensors"
    if record["sha256"] != sha256_file(path):
        raise ValueError(f"{name}: golden hash mismatch")
    ref = load_file(path)
    if set(ref) != {*_STATES, "input_ids", "output_ids"}:
        raise ValueError(f"{name}: incomplete capture")
    length = TOKEN_COUNTS[name]
    count = record["generated_tokens"]
    if (
        record["prompt_tokens"] != length
        or type(count) is not int
        or not 1 <= count <= MAX_NEW_TOKENS
    ):
        raise ValueError(f"{name}: invalid token counts")
    for key, n in (("input_ids", length), ("output_ids", count)):
        ids = ref[key]
        if ids.dtype != torch.long or ids.shape != (n,) or not ((ids >= 0) & (ids < 256)).all():
            raise ValueError(f"{name}: invalid {key}")
    outputs = ref["output_ids"].tolist()
    if any(t in (2, 3) for t in outputs[:-1]) or (
        count < MAX_NEW_TOKENS and outputs[-1] not in (2, 3)
    ):
        raise ValueError(f"{name}: truncated or extended greedy result")
    for key in _STATES:
        x = ref[key]
        width = 256 if key == "logits" else 64
        if x.dtype != torch.float32 or x.shape != (length, width) or not torch.isfinite(x).all():
            raise ValueError(f"{name}: invalid reference {key}")
        check = record["cached_vs_full"][key]
        if not (
            0 <= check["max_abs"] < math.inf
            and all(0 <= check[k] <= FP32_LIMIT for k in ("relative_l2", "step_relative_l2"))
        ):
            raise ValueError(f"{name}: failed HF reference {key}")
    if ref["logits"][-1].argmax().item() != outputs[0]:
        raise ValueError(f"{name}: first token disagrees with HF logits")
    return ref


def verify_golden(root: Path) -> tuple[dict, dict[str, list[int]]]:
    """Require the B manifest and all 20 files. Never take case paths from untrusted JSON."""
    manifest = json.loads((root / "manifest.json").read_text(), object_pairs_hook=_unique)
    expected = {
        "scope": "tiny_muse_cpu_fp32",
        "revision": REVISION,
        "manifest_sha256": MANIFEST_SHA256,
        "case_set_sha256": TINY_SHA256,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "stop_ids": [2, 3],
    }
    if manifest.get("complete") is not True or any(
        manifest.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("incomplete or incompatible tiny Muse golden")
    if tuple(manifest["cases"]) != CASE_IDS or set(manifest["model"]) != _MODEL_FILES:
        raise ValueError("incomplete or reordered Muse inventory")
    for key, digest in manifest["model"].items():
        if sha256_file(root / "model" / key) != digest:
            raise ValueError(f"model hash mismatch: {key}")
    generation = json.loads(
        (root / "model/generation_config.json").read_text(), object_pairs_hook=_unique
    )
    if generation.get("eos_token_id") != manifest["stop_ids"]:
        raise ValueError("inconsistent Muse stop IDs")
    cases = {}
    for name, record in manifest["cases"].items():
        cases[name] = _read_case(root, name, record)["input_ids"].tolist()
    _verify(cases, TINY_SHA256)
    return manifest, cases


def _measure(actual, expected):
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or not torch.isfinite(actual).all()
    ):
        raise ValueError("wrong activation shape, dtype or nonfinite values")
    delta = actual - expected
    rel = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
    per_row = delta.norm(dim=1) / expected.norm(dim=1).clamp_min(1e-12)
    peak = per_row.max().item()
    if not math.isfinite(rel) or not math.isfinite(peak):
        raise ValueError("nonfinite relative error")
    errors = {"relative_l2": rel, "max_position_l2": peak, "max_abs": delta.abs().max().item()}
    if max(rel, peak) <= FP32_LIMIT:
        return errors, None
    pos = (
        int((per_row > FP32_LIMIT).nonzero()[0, 0]) if peak > FP32_LIMIT else int(per_row.argmax())
    )
    col = int(delta[pos].abs().argmax())
    return errors, {
        "position": pos,
        "index": col,
        "actual": actual[pos, col].item(),
        "expected": expected[pos, col].item(),
    }


@torch.inference_mode()
def compare_case(model, ref: dict, *, paged: bool = False, chunk_size: int = 0) -> dict:
    """One isolated sequence. Capture prefill by chunk and decode from the engine's own choices."""
    if chunk_size < 0:
        raise ValueError("chunk size must be nonnegative")
    ids = ref["input_ids"].tolist()
    expected = ref["output_ids"].tolist()
    capacity = len(ids) + MAX_NEW_TOKENS
    if paged:
        cm = MuseCacheManager(model.cache_spec, (capacity + 63) // 64, 64, 1)
        seq = Sequence(ids)
    else:
        cache = SequenceCache.for_model(model, capacity)

    def forward(tokens, start, capture=None):
        prefill = capture is not None
        batch = Batch.single(tokens, start, prefill, model.device)
        if paged:
            seq.num_computed = start
            cm.allocate(seq, len(tokens))
            batch.seqs = [seq]
            view = cm.view(batch)
        else:
            view = cache
        return model.forward(batch, view, all_positions=prefill, capture=capture)

    chunks = []
    step = chunk_size or len(ids)
    for start in range(0, len(ids), step):
        capture = {}
        hidden = forward(ids[start : start + step], start, capture)
        capture["logits"] = model.logits(hidden, all_positions=True)
        chunks.append(capture)
    first = None
    errors = {}
    for key in _STATES:
        values = torch.cat([c[key] for c in chunks])
        errors[key], mismatch = _measure(values, ref[key])
        if mismatch and first is None:
            first = {"layer": key, **mismatch}
    generated = []
    # The engine's single-row projection can round differently from a full-prompt projection.
    hidden = hidden[-1:]
    for i in range(MAX_NEW_TOKENS):
        logits = model.logits(hidden)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite decode logits")
        token = int(logits.argmax())
        generated.append(token)
        if first is None and (i >= len(expected) or token != expected[i]):
            target = expected[i] if i < len(expected) else None
            first = {
                "layer": "greedy",
                "position": i,
                "expected": target,
                "actual": token,
                "actual_score": logits[token].item(),
                "target_score": logits[target].item() if target is not None else None,
            }
        if token in model.eos_token_ids or i + 1 == MAX_NEW_TOKENS:
            break
        hidden = forward([token], len(ids) + i)
    if paged:
        cm.free(seq)
        cm.check_idle()
    if first is None and generated != expected:
        first = {
            "layer": "length",
            "position": len(generated),
            "expected": len(expected),
            "actual": len(generated),
        }
    return {
        "passed": first is None,
        "first_divergence": first,
        "errors": errors,
        "output_ids": generated,
        "greedy_match": generated == expected,
    }


def compare(root: Path, *, paged: bool = False, chunk_size: int = 0) -> dict:
    if chunk_size < 0:
        raise ValueError("chunk size must be nonnegative")
    manifest, _ = verify_golden(root)
    model = MuseForCausalLM(load_muse(root / "model"))
    if list(model.eos_token_ids) != manifest["stop_ids"]:
        raise ValueError("wrong engine stop IDs")
    results = {}
    for name, record in manifest["cases"].items():
        ref = _read_case(root, name, record)
        results[name] = compare_case(model, ref, paged=paged, chunk_size=chunk_size)
    errors = [e for r in results.values() for e in r["errors"].values()]
    return {
        "scope": manifest["scope"],
        "version": read_version(),
        "manifest_sha256": sha256_file(root / "manifest.json"),
        "paged": paged,
        "chunk_size": chunk_size,
        "passed": sum(r["passed"] for r in results.values()),
        "max_relative_l2": max(e["relative_l2"] for e in errors),
        "max_position_l2": max(e["max_position_l2"] for e in errors),
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.resolve().is_relative_to(args.golden.resolve()):
        parser.error("keep reports outside the golden directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('{"complete":false}\n')
    try:
        result = compare(args.golden, paged=args.paged, chunk_size=args.chunk_size)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, SafetensorError) as e:
        parser.error(str(e))
    args.output.write_text(
        json.dumps({"complete": True, **result}, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Tiny Muse CPU FP32 {result['passed']}/20, max L2 {result['max_relative_l2']:.6g}, position {result['max_position_l2']:.6g}"
    )
    if result["passed"] != len(CASE_IDS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
