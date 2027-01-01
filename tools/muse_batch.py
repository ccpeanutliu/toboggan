"""M5-Muse-H: identical 64-token greedy results under changing request membership."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import SafetensorError

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tools.common.version import read_version, sha256_file
from tools.golden.muse_prompts import (
    CASE_IDS,
    LONG_IDS,
    MIXED_IDS,
    MUSE_SHA256,
    TINY_SHA256,
    _verify,
)
from tools.layerdiff.muse import verify_golden

STEPS = 64
_LONG_ORDER = (LONG_IDS[0], "raw_one_word", LONG_IDS[1], "chat_zh")


def _first_difference(reference: list[int], actual: list[int]) -> int | None:
    for i, (a, b) in enumerate(zip(reference, actual, strict=False)):
        if a != b:
            return i
    if len(reference) != STEPS or len(actual) != STEPS:
        return min(len(reference), len(actual), STEPS)
    return None


def _sweep(model, prompts, baseline, order, concurrency):
    # Enough room to keep every active sequence resident. A prefill adds one new
    # request at a time, while the earlier requests still have tokens left.
    if len(set(order)) != len(order) or len(order) < 2:
        raise ValueError("expected distinct requests")
    limit = max(len(prompts[name]) for name in order) + STEPS
    slots = min(concurrency, len(order))
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=((limit + 63) // 64) * slots,
            block_size=64,
            scheduler=SchedulerConfig(max_num_seqs=slots, max_model_len=limit),
        ),
    )
    params = SamplingParams(temperature=0, max_tokens=STEPS, ignore_eos=True)
    requests = {}
    completed = set()
    shared = {name: 0 for name in order}
    peak = 0
    arrivals = {}
    for step in range(len(order) * STEPS):
        if len(requests) < len(order) and len(requests) - len(completed) < slots:
            name = order[len(requests)]
            seq = engine.add_request(prompts[name], params)
            if seq in requests:
                raise RuntimeError("reused request handle")
            requests[seq] = name
            arrivals[name] = step
        finished = engine.step()
        batch = engine.last_batch
        if not batch or len(set(batch)) != len(batch) or len(batch) > slots:
            raise RuntimeError("stalled or invalid Muse batch")
        if any(s not in requests or s in completed for s in batch):
            raise RuntimeError("unknown or finished request was scheduled")
        # Evidence of joint decoding, not just concurrent residence in the queue.
        if len(batch) > 1 and all(len(s.output_ids) > 1 for s in batch):
            peak = max(peak, len(batch))
            names = {requests[s] for s in batch}
            for name in names:
                if name not in LONG_IDS or names.intersection(MIXED_IDS):
                    shared[name] += 1
        for seq in finished:
            if seq not in batch or seq in completed:
                raise RuntimeError("unexpected or duplicate completion")
            completed.add(seq)
        if len(completed) == len(order):
            break
    if engine.has_unfinished() or len(completed) != len(order):
        raise RuntimeError("Muse sweep exceeded step budget or lost a request")
    engine.cache.check_idle()
    results = {}
    for seq, name in requests.items():
        diff = _first_difference(baseline[name], seq.output_ids)
        ok = (
            seq.finished
            and peak == slots
            and seq.prompt_ids == prompts[name]
            and all(type(t) is int and 0 <= t < model.cfg.vocab_size for t in seq.output_ids)
            and seq.error is None
            and seq.finish_reason == "length"
            and diff is None
            and shared[name] > 0
        )
        results[name] = {
            "passed": ok,
            "first_diff": diff,
            "output_ids": seq.output_ids,
            "shared_decode_steps": shared[name],
            "arrival_step": arrivals[name],
            "finish_reason": seq.finish_reason,
            "error": None if seq.error is None else type(seq.error).__name__,
        }
    return {
        "cases": results,
        "peak_decode_batch": peak,
        "steps": engine.num_steps,
        "same": sum(r["passed"] for r in results.values()),
    }


@torch.inference_mode()
def run_batch(model, prompts: dict[str, list[int]], *, concurrency: int = 4) -> dict:
    """Run the same checks on a loaded tiny CPU or real BF16 model, on its own device."""
    if type(concurrency) is not int or concurrency not in (2, 4, 8):
        raise ValueError("expected concurrency 2, 4 or 8")
    tiny = model.cfg.vocab_size == 256
    digest = TINY_SHA256 if tiny else MUSE_SHA256
    _verify(prompts, digest)
    baseline = {name: greedy(model, prompts[name], STEPS, stop_at_eos=False) for name in CASE_IDS}
    sweeps = {
        "dynamic": _sweep(model, prompts, baseline, MIXED_IDS, concurrency),
        "reverse": _sweep(model, prompts, baseline, tuple(reversed(MIXED_IDS)), concurrency),
        "long": _sweep(model, prompts, baseline, _LONG_ORDER, concurrency),
    }
    same = sum(
        all(sweeps[s]["cases"][name]["passed"] for s in ("dynamic", "reverse"))
        for name in MIXED_IDS
    )
    return {
        "passed": same == 18 and sweeps["long"]["same"] == 4,
        "same": same,
        "scope": "tiny_muse" if tiny else "muse_30b",
        "case_set_sha256": digest,
        "concurrency": concurrency,
        "max_tokens": STEPS,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "version": read_version(),
        "alone": baseline,
        "sweeps": sweeps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.golden.resolve()):
        parser.error("keep reports outside the golden directory")
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('{"complete":false}\n')
    try:
        _, prompts = verify_golden(args.golden)
        model = MuseForCausalLM(load_muse(args.golden / "model"))
        result = run_batch(model, prompts, concurrency=args.concurrency)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        AttributeError,
        SafetensorError,
    ) as exc:
        parser.error(str(exc))
    result["manifest_sha256"] = sha256_file(args.golden / "manifest.json")
    args.output.write_text(json.dumps({"complete": True, **result}, indent=2) + "\n")
    print(
        f"Tiny Muse CPU FP32: {result['same']}/18 at {STEPS} tokens, long + short {result['sweeps']['long']['same']}/4"
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
