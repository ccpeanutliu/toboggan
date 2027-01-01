"""M6-H3: single-request greedy Qwen MTP comparison (offline, no server).

python -m tools.m6.mtp_bench --model-dir ~/models/Qwen3.5-0.8B --output work/mtp.json
"""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import torch

from engine.frontend.tokenizer import Tokenizer
from engine.loader.safetensors import load_qwen3_8
from engine.models.config import Qwen3_8Config
from engine.models.mtp import load_mtp
from tools.bench.client import percentile

PROMPTS = {
    "sequence": "1,2,3,4,",
    "python": "def fibonacci(n):\n    if n <= 1:\n        return n\n    ",
    "zh": "臺灣的首都是",
}
MODES = (0, 1, 2, 3)
COUNTS = ("proposed", "accepted", "rounds", "replayed", "target_calls")


class _TimedDraft:
    """Host time including any device waits inside propose, not isolated kernel time."""

    def __init__(self, draft):
        self.draft = draft
        self.ns = 0
        self.tokens = 0

    def propose(self, ids, hidden, max_tokens):
        start = perf_counter_ns()
        result = self.draft.propose(ids, hidden, max_tokens)
        self.ns += perf_counter_ns() - start
        self.tokens += len(result)
        return result


def _measure(generate, model, draft, length, ids, max_tokens, stops, packed):
    timed = _TimedDraft(draft) if length else None
    cuda = model.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    start = perf_counter_ns()
    result = generate(
        model,
        list(ids),
        max_tokens=max_tokens,
        stop_ids=stops,
        proposer=timed,
        draft_length=length,
        packed=packed and length > 0,
    )
    if cuda:
        torch.cuda.synchronize(model.device)
    ms = (perf_counter_ns() - start) / 1e6
    output = result.output_ids
    counts = {field: getattr(result, field) for field in COUNTS}
    if (
        not isinstance(output, list)
        or not 1 <= len(output) <= max_tokens
        or any(type(t) is not int or not 0 <= t < model.cfg.vocab_size for t in output)
        or any(t in stops for t in output[:-1])
        or result.finish_reason not in ("stop", "length")
        or (result.finish_reason == "stop") != (output[-1] in stops)
        or (result.finish_reason == "length" and len(output) != max_tokens)
        or any(type(c) is not int or c < 0 for c in counts.values())
        or not result.target_calls
        or ms <= 0
        or result.proposed > result.rounds * length
        or result.proposed != (timed.tokens if timed else 0)
        or result.accepted > min(result.proposed, len(output))
        or (not length and (result.rounds or result.replayed))
    ):
        raise ValueError("invalid generation result or MTP accounting")
    return {
        "draft_length": length,
        "packed": packed and length > 0,
        "output_ids": list(output),
        "finish_reason": result.finish_reason,
        **counts,
        "latency_ms": ms,
        "draft_host_ms": timed.ns / 1e6 if timed else 0.0,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device) if cuda else None,
    }


def _summary(rows, baseline_ms):
    counts = {key: sum(row[key] for row in rows) for key in COUNTS}
    times = [row["latency_ms"] for row in rows]
    elapsed = sum(times)
    tokens = sum(len(row["output_ids"]) for row in rows)
    return {
        "draft_length": rows[0]["draft_length"],
        "requests": len(rows),
        "tokens": tokens,
        **counts,
        "accepted_fraction": counts["accepted"] / counts["proposed"]
        if counts["proposed"]
        else None,
        "latency_ms": {"p50": percentile(times, 0.5), "p95": percentile(times, 0.95)},
        "total_ms": elapsed,
        "draft_host_ms": sum(row["draft_host_ms"] for row in rows),
        "tokens_per_second": 1000 * tokens / elapsed,
        "speedup_vs_off": baseline_ms / elapsed if baseline_ms is not None else None,
        "extra_ms_vs_off": elapsed - baseline_ms if baseline_ms is not None else None,
        "peak_allocated_bytes": max(
            (
                row["peak_allocated_bytes"]
                for row in rows
                if row["peak_allocated_bytes"] is not None
            ),
            default=None,
        ),
    }


def benchmark(generate, model, draft, prompts, *, max_tokens, stops, warmup, repeats, packed=False):
    """Compare all trials against the first off result per prompt, including warmup."""
    if type(packed) is not bool:
        raise ValueError("packed must be boolean")
    trials = []
    reference = {}
    failures = []
    for rep in range(-warmup, repeats):
        for name, ids in prompts.items():
            # Alternate paired order to avoid always placing the longest draft last.
            order = MODES if rep % 2 == 0 else MODES[::-1]
            rows = [
                _measure(generate, model, draft, n, ids, max_tokens, stops, packed) for n in order
            ]
            off = next(row for row in rows if row["draft_length"] == 0)
            expected = reference.setdefault(name, off)
            for row in rows:
                row.update(case=name, trial=rep, prompt_tokens=len(ids))
                if (
                    row["output_ids"] != expected["output_ids"]
                    or row["finish_reason"] != expected["finish_reason"]
                ):
                    failures.append(
                        {"case": name, "trial": rep, "draft_length": row["draft_length"]}
                    )
                trials.append(row)
    measured = [row for row in trials if row["trial"] >= 0]
    for length in MODES[1:]:
        if not any(row["proposed"] for row in measured if row["draft_length"] == length):
            failures.append({"draft_length": length, "reason": "no measured draft tokens"})
    base = sum(row["latency_ms"] for row in measured if row["draft_length"] == 0)
    summaries = [
        _summary([row for row in measured if row["draft_length"] == n], None if failures else base)
        for n in MODES
    ]
    return {
        "packed": packed,
        "passed": not failures,
        "failures": failures,
        "summary": summaries,
        "trials": trials,
    }


def run(path: Path, device: str, max_tokens: int, warmup: int, repeats: int, packed: bool = False):
    if not 2 <= max_tokens <= 256 or not 0 <= warmup <= 10 or not 1 <= repeats <= 100:
        raise ValueError("expected 2..256 tokens, 0..10 warmup and 1..100 repeats")
    if device not in ("cpu", "cuda") or (
        device == "cuda"
        and (
            not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        )
    ):
        raise ValueError("expected CPU FP32 or CUDA with native BF16")
    cfg = Qwen3_8Config.from_dir(path)
    name = {
        (24, 1024, 8, 2, 256, 3584, True): "Qwen3.5-0.8B",
        (64, 5120, 24, 4, 256, 17408, False): "Qwen3.8-27B",
    }.get(
        (
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.intermediate_size,
            cfg.tie_word_embeddings,
        )
    )
    if not name or cfg.vocab_size != 248320:
        raise ValueError("expected Qwen3.5-0.8B or Qwen3.8-27B")
    from engine.core.speculative import generate_speculative

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = Tokenizer(path)
    prompts = {
        case: tokenizer.encode(text, add_special_tokens=False) for case, text in PROMPTS.items()
    }
    stops = tuple(
        dict.fromkeys(
            [
                *cfg.eos_token_ids,
                *([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []),
            ]
        )
    )
    model, _ = load_qwen3_8(path, dtype, device)
    draft = load_mtp(path, model)
    report = benchmark(
        generate_speculative,
        model,
        draft,
        prompts,
        max_tokens=max_tokens,
        stops=stops,
        warmup=warmup,
        repeats=repeats,
        packed=packed,
    )
    report.update(
        model=name,
        device=device,
        dtype=str(dtype),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        threads=torch.get_num_threads(),
        max_tokens=max_tokens,
        stop_ids=stops,
        warmup=warmup,
        repeats=repeats,
        draft_weight_bytes=sum(p.nbytes for p in draft.block.parameters()),
        notes=[
            "Single request, greedy. Timings include prefill, draft, verification and replay, excluding load and tokenize.",
            "Trials below zero warm up all modes and are excluded from performance summaries.",
            "Host draft time includes waits. CUDA peak includes both resident models even with drafts disabled.",
            "Speedup is total off time divided by mode time for identical completed outputs.",
        ],
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Offline experiment only: verify proposals together. The 0-draft control always decodes one token at a time.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    model_dir = args.model_dir.expanduser().resolve()
    output = args.output.expanduser() if args.output else None
    if output:
        output = output.parent.resolve() / output.name
        # samefile also handles case-insensitive filesystems and directory aliases.
        if (
            output.is_relative_to(model_dir)
            or output.is_symlink()
            or output.is_dir()
            or (
                model_dir.exists()
                and any(parent.exists() and parent.samefile(model_dir) for parent in output.parents)
            )
        ):
            parser.error("--output must be a report file outside --model-dir, not a symbolic link")
    try:
        report = run(
            model_dir, args.device, args.max_tokens, args.warmup, args.repeats, args.packed
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Replacing a file also avoids truncating a checkpoint via a hard link.
        with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
            tmp.write(payload + "\n")
        try:
            Path(tmp.name).replace(output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
