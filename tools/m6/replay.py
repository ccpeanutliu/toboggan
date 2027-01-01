"""M6-F: deterministic arrivals, actual engine steps and cross-request prefix reuse.

OMP_NUM_THREADS=1 python -m tools.m6.replay --output work/m6/replay.json
Use --device cuda for tiny BF16. Always compare with whole-prompt cache-off.
"""

import argparse
import gc
import json
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import torch

from engine.cache.prefix import PrefixStats
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse, save_tiny
from tools.bench.client import percentile
from tools.common.version import read_version, sha256_text
from tools.m6.baseline import BLOCK_SIZE, Case, tiny_model, workloads

MODES = ("off", "cold", "warm", "isolated", "pressure_off", "pressure")
PARAMS = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
Trace = tuple[tuple[int, Case], ...]


def traces() -> dict[str, Trace]:
    """Arrival offsets in ms. Use all 24 inputs from A exactly once per mode."""
    groups = workloads()

    def alternate(a, b):
        return [case for pair in zip(groups[a], groups[b], strict=True) for case in pair]

    return {
        "chatbot": tuple(
            zip((0, 2, 5, 9, 14, 20, 27, 35), alternate("system", "chat"), strict=True)
        ),
        "rag": tuple(zip((0, 1, 4, 6, 11, 13, 18, 22), alternate("rag", "zero"), strict=True)),
        "batch": tuple((0, case) for case in groups["tool"] + groups["mixed"]),
    }


def _engine(model, trace, mode, interval):
    lengths = [len(c.prompt_ids) for _, c in trace]
    limit = max(lengths) + PARAMS.max_tokens
    pressure = mode in ("pressure_off", "pressure")
    # Small pool: one full-length sequence or the first two prompts and
    # their initial decode step. Further decoding can force preemption.
    if pressure:
        pages = max(ceil(limit / BLOCK_SIZE), sum(ceil((n + 1) / BLOCK_SIZE) for n in lengths[:2]))
    else:
        pages = sum(ceil((n + PARAMS.max_tokens) / BLOCK_SIZE) for n in lengths)
    entries = 0 if mode in ("off", "pressure_off") else (2 if pressure else 64)
    return LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=pages,
            block_size=BLOCK_SIZE,
            scheduler=SchedulerConfig(max_num_seqs=4, max_model_len=limit),
            prefix_interval=interval,
            prefix_entries=entries,
        ),
    )


def _stats(store):
    return asdict(store.stats if store is not None else PrefixStats())


def _measure(model, trace: Trace, mode: str, interval: int):
    gc.collect()  # Drop the previous manager/store reference cycle outside the timer.
    engine = _engine(model, trace, mode, interval)
    cm, cuda = engine.cache, model.device.type == "cuda"
    store = cm.prefix
    if mode == "warm":
        prime = trace[0][1]
        seq = engine.add_request(list(prime.prompt_ids), PARAMS)
        seq.prefix_scope = prime.scope
        while engine.has_unfinished():
            engine.step()
            if not engine.last_step_ran or seq.error:
                raise RuntimeError("warmup failed") from seq.error
    before = _stats(store)
    peak = store.state_bytes if store is not None else 0
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    rows = {}
    joint_steps = steps = 0
    start = monotonic()
    while len(rows) < len(trace) or engine.has_unfinished():
        while len(rows) < len(trace):
            delay, case = trace[len(rows)]
            due = start + delay / 1000
            if (remaining := due - monotonic()) > 0:
                if engine.has_unfinished():
                    break
                sleep(remaining)
                continue
            seq = engine.add_request(list(case.prompt_ids), PARAMS)
            seq.prefix_scope = case.name if mode == "isolated" else case.scope
            rows[seq] = {
                "name": case.name,
                "arrival_ms": delay,
                "prompt_tokens": len(case.prompt_ids),
            }
        output_counts = {s: len(s.output_ids) for s in rows}
        engine.step()
        if cuda:
            torch.cuda.synchronize()
        end = monotonic()
        steps += 1
        if not engine.last_step_ran or steps > 10000:
            raise RuntimeError("stalled replay")
        if store is not None:
            peak = max(peak, store.state_bytes)
        decoding = 0
        for seq in engine.last_batch:
            row = rows[seq]
            if seq.error:
                raise RuntimeError(f"failed request {row['name']}") from seq.error
            due = start + row["arrival_ms"] / 1000
            if "wait_ms" not in row:
                row["wait_ms"] = (engine.last_batch_scheduled_at - due) * 1000
            if seq.output_ids and "ttft_ms" not in row:
                row["ttft_ms"] = (end - due) * 1000
            if 0 < output_counts[seq] < len(seq.output_ids):
                decoding += 1
            if seq.finished:
                row.update(
                    latency_ms=(end - due) * 1000,
                    output_ids=seq.output_ids,
                    finish_reason=seq.finish_reason,
                    preemptions=seq.num_preemptions,
                    prefix_hit_tokens=seq.prefix_hit_tokens,
                )
        joint_steps += decoding >= 2
    wall = end - start
    stats = {k: v - before[k] for k, v in _stats(store).items()}
    pool = (
        cm.num_blocks * cm.block_size * cm.spec.kv_bytes_per_token
        + cm.num_slots * cm.spec.state_bytes_per_seq
    )
    if store is not None:
        store.clear()
    cm.check_idle()
    requests = list(rows.values())
    result = {
        "requests": requests,
        "wall_s": wall,
        "joint_decode_steps": joint_steps,
        "prompt_tokens": sum(r["prompt_tokens"] for r in requests),
        "requests_per_s": len(rows) / wall,
        "output_tokens_per_s": sum(len(r["output_ids"]) for r in requests) / wall,
        "preemptions": sum(r["preemptions"] for r in requests),
        "prefix_stats": stats,
        "warmup_stats": before,
        "entries": engine.config.prefix_entries,
        "kv_pages": cm.num_blocks,
        "pool_bytes": pool,
        "peak_snapshot_bytes": peak,
        "peak_cache_tensor_bytes": pool + peak,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    }
    for metric in ("wait_ms", "ttft_ms", "latency_ms"):
        values = [r[metric] for r in requests]
        result[metric] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    return result


def _differences(actual, reference):
    diffs = []
    for got, expected in zip(actual, reference, strict=True):
        if got["name"] != expected["name"]:
            raise ValueError("different replay order")
        a, b = got["output_ids"], expected["output_ids"]
        reasons = (got["finish_reason"], expected["finish_reason"])
        if a != b or len(a) != PARAMS.max_tokens or reasons != ("length", "length"):
            first = next(
                (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None,
            )
            diffs.append(
                {
                    "name": got["name"],
                    "first_difference_index": first,
                    "actual_reason": reasons[0],
                    "expected_reason": reasons[1],
                }
            )
    return diffs


def replay(model, trace: Trace, *, interval: int, repeats: int):
    """Rotate order and retain every observation, including differences from run one."""
    runs = []
    for i in range(repeats):
        order = MODES if i % 2 == 0 else MODES[::-1]
        runs.append({mode: _measure(model, trace, mode, interval) for mode in order})
    passed = True
    for run in runs:
        for mode, row in run.items():
            row["differences"] = _differences(row["requests"], runs[0]["off"]["requests"])
            if mode == "isolated" and row["prefix_stats"]["hits"]:
                raise RuntimeError("unexpected reuse across isolated requests")
            passed &= not row["differences"]
    ranges = {}
    for mode in MODES:
        data = [run[mode] for run in runs]

        def spread(values):
            return {"min": min(values), "median": median(values), "max": max(values)}

        ranges[mode] = {
            "ttft_p95_ms": spread([d["ttft_ms"]["p95"] for d in data]),
            "output_tokens_per_s": spread([d["output_tokens_per_s"] for d in data]),
        }
    return {"outputs_match": passed, "ranges": ranges, "runs": runs}


def _model(name, device):
    if device == "cpu":
        return tiny_model(name)
    with TemporaryDirectory() as work:
        root = Path(work)
        if name == "muse":
            build_tiny_muse(seed=0).save_pretrained(root)
            return MuseForCausalLM(load_muse(root, torch.bfloat16, device))
        save_tiny(name, root, seed=0)
        return load_qwen3_8(root, torch.bfloat16, device, request_local=True)[0]


def run(device: str, repeats: int, interval: int):
    if device not in ("cpu", "cuda") or (
        device == "cuda"
        and (
            not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        )
    ):
        raise ValueError("expected CPU or CUDA with native BF16")
    if repeats < 1 or interval < 64 or interval % 64:
        raise ValueError("use positive repeats and a positive multiple of 64 for both tiny models")
    plans = traces()
    results = {}
    for name in ("muse", "qwen3_8"):
        model = _model(name, device)
        # Unmeasured warmup for the common forward path. No prefix entries carry over.
        one = ((0, plans["batch"][0][1]),)
        _measure(model, one, "off", interval)
        results[name] = {
            label: replay(model, trace, interval=interval, repeats=repeats)
            for label, trace in plans.items()
        }
        del model
    trace = {k: [(delay, asdict(case)) for delay, case in v] for k, v in plans.items()}
    return {
        "version": read_version(),
        "trace_sha256": sha256_text(json.dumps(trace)),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "dtype": "bf16" if device == "cuda" else "fp32",
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "seed": 0,
        "interval": interval,
        "block_size": BLOCK_SIZE,
        "output_tokens": PARAMS.max_tokens,
        "repeats": repeats,
        "reuse": "exact_prompt" if device == "cuda" else "prefix",
        "outputs_match": all(
            item["outputs_match"] for groups in results.values() for item in groups.values()
        ),
        "limits": [
            "Tiny synthetic inputs only. No release, production traffic, or vLLM comparison.",
            "P95 uses eight requests per profile and includes delays from scheduled arrival. Compare repeated ranges.",
            "Warm primes the first case once. Isolated gives every request a fresh scope. Pressure uses a smaller pool.",
            "CPU cache bytes count allocated pool tensors plus snapshots sampled at step boundaries, excluding temporary buffers.",
            "CUDA synchronizes each step. Process peak includes weights. Prefix timers count host submission only.",
            "Outputs and stop reasons compared to the first unchunked cache-off replay; FP32 differences include splitting effects.",
        ],
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("work/m6/replay.json"))
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.device, args.repeats, args.interval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
    if not report["outputs_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
