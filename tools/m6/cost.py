"""M6-B: offline prefix checkpoint capacity and tiny-model copy/prefill timings.

python -m tools.m6.cost --output work/m6-cost.json
"""

import argparse
import json
import math
import statistics
import tempfile
import time
from functools import partial
from pathlib import Path

import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.muse import MuseCacheManager, MuseCacheSpec
from engine.cache.spec import CacheSpec, StateShape
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse, save_tiny

INTERVALS = (256, 512, 1024, 2048)
PREFIXES = (128, *INTERVALS, 2047, 2049, 4096, 8192)
MIB = 2**20


def release_specs() -> dict[str, CacheSpec]:
    # Muse 4bc2b405 (docs/M5-MUSE.md, test_muse_cache.py) and Qwen3.8-27B
    # (docs/open-questions.md, M1). Only layer counts matter for these sums.
    bf16 = torch.bfloat16
    return {
        "muse": MuseCacheSpec(
            list(range(52)),
            2,
            128,
            bf16,
            [],
            sliding_layers=tuple(i for i in range(52) if i % 4 != 3),
            window=2048,
        ),
        "qwen": CacheSpec(
            [i for i in range(64) if i % 4 == 3],
            4,
            256,
            bf16,
            [
                StateShape(i, (10240, 3), bf16, (48, 128, 128), torch.float32)
                for i in range(64)
                if i % 4 != 3
            ],
        ),
    }


def capacity(spec: CacheSpec, prefix: int, interval: int, gpu_bytes: int, cpu_bytes: int) -> dict:
    """Retain every aligned checkpoint on one path; global KV pages stay shared on GPU."""
    if (
        any(type(n) is not int or n < 0 for n in (prefix, gpu_bytes, cpu_bytes))
        or type(interval) is not int
        or interval not in INTERVALS
    ):
        raise ValueError("expected nonnegative prefix/budgets and a supported interval")
    count, tail = divmod(prefix, interval)
    kv = (prefix - tail) * spec.kv_bytes_per_token
    state = spec.state_bytes_per_seq

    def placement(total):
        return {
            "gpu": {
                "gpu_bytes": kv + total,
                "cpu_bytes": 0,
                "independent_paths": gpu_bytes // (kv + total) if count else 0,
            },
            "cpu": {
                "gpu_bytes": kv,
                "cpu_bytes": total,
                "independent_paths": min(gpu_bytes // kv, cpu_bytes // total) if count else 0,
            },
        }

    row = {
        "prefix_tokens": prefix,
        "interval": interval,
        "checkpoints": count,
        "reusable_tokens": prefix - tail,
        "tail_tokens": tail,
        "global_kv_bytes": kv,
        "state_bytes": count * state,
        "placement": placement(count * state),
    }
    if isinstance(spec, MuseCacheSpec):
        # Alternative packing, no cross-checkpoint deduplication. The full ring is
        # conservative: the next query only reads the last window-1 previous rows.
        rows = sum(min(i * interval, spec.window) for i in range(1, count + 1))
        compact = rows * (state // spec.window)
        row.update(valid_rows_bytes=compact, valid_rows_placement=placement(compact))
    return row


def break_even_hits(save_ms: float, restore_ms: float, reread_ms: float) -> int | None:
    """Minimum additional hits for nonnegative net savings after saving one path."""
    if not all(
        type(v) in (int, float) and math.isfinite(v) and v >= 0
        for v in (save_ms, restore_ms, reread_ms)
    ):
        raise ValueError("times must be finite and nonnegative")
    if reread_ms <= restore_ms:
        return None
    return max(1, math.ceil(save_ms / (reread_ms - restore_ms)))


def _time_ms(fn, cuda):
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def _samples(values, warmup):
    times = values[warmup:]
    return {"median_ms": statistics.median(times), "samples_ms": times}


def _copy_timing(source, target, warmup, repeats):
    saved = [torch.empty_like(t, device=target) for t in source]
    restored = [torch.empty_like(t) for t in source]
    cuda = source[0].is_cuda

    def copy(dst, src):
        for a, b in zip(dst, src, strict=True):
            a.copy_(b)

    saves, restores = [], []
    for _ in range(warmup + repeats):
        saves.append(_time_ms(lambda: copy(saved, source), cuda))
        restores.append(_time_ms(lambda: copy(restored, saved), cuda))
    if not all(torch.equal(a, b) for a, b in zip(source, restored, strict=True)):
        raise RuntimeError("checkpoint copy did not round-trip")
    return {
        "storage": target,
        "save": _samples(saves, warmup),
        "restore": _samples(restores, warmup),
        "verified": True,
    }


@torch.inference_mode()
def measure(model, warmup: int, repeats: int) -> dict:
    """Read a fresh prefix per trial, then copy the actual slot contents without the KV pages."""
    spec, device = model.cache_spec, model.device
    cuda = device.type == "cuda"
    manager = MuseCacheManager if isinstance(spec, MuseCacheSpec) else PagedCacheManager
    pool = manager(spec, max(INTERVALS) // 16, 16, 1, device)
    pools = (
        (pool.local_k, pool.local_v)
        if isinstance(pool, MuseCacheManager)
        else (pool.conv, pool.recurrent)
    )
    state = [tensor[0] for layer in pools for tensor in layer.values()]
    size = sum(t.nbytes for t in state)
    if size != spec.state_bytes_per_seq:
        raise RuntimeError("state allocation disagrees with cache spec")

    results = []
    for length in (128, *INTERVALS):
        ids = [4 + i % 240 for i in range(length)]
        times = []
        for trial in range(warmup + repeats):
            seq = Sequence(ids)
            pool.allocate(seq, length)
            batch = Batch.single(ids, 0, True, device)
            batch.seqs = [seq]
            view = pool.view(batch)
            times.append(_time_ms(partial(model.forward, batch, view), cuda))
            if length != max(INTERVALS) or trial != warmup + repeats - 1:
                pool.free(seq)
        results.append({"prefix_tokens": length, "reread": _samples(times, warmup)})

    # Only the last 2048-token run fills the entire Muse ring. Copy full slots,
    # never include unused rows of shorter reads or time KV page duplication.
    copies = []
    for target in ("cuda", "cpu") if cuda else ("cpu",):
        copy = _copy_timing(state, target, warmup, repeats)
        copy["break_even"] = [
            {
                "prefix_tokens": row["prefix_tokens"],
                "interval": step,
                "hits": break_even_hits(
                    (row["prefix_tokens"] // step) * copy["save"]["median_ms"],
                    copy["restore"]["median_ms"],
                    row["reread"]["median_ms"],
                ),
            }
            for row in results
            for step in INTERVALS
            if row["prefix_tokens"] >= step
        ]
        copies.append(copy)
    pool.free(seq)
    pool.check_idle()
    return {"full_state_bytes": size, "copies": copies, "prefill": results}


def run(device: str, warmup: int, repeats: int, gpu_mib: int, cpu_mib: int) -> dict:
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device unavailable")
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("CUDA device must support BF16")
    if not (0 <= warmup <= 100 and 1 <= repeats <= 100):
        raise ValueError("warmup must be 0..100, repeats 1..100")
    estimates = {}
    for name, spec in release_specs().items():
        estimates[name] = {
            "model": "Muse Glimmer 1.5 30B" if name == "muse" else "Qwen3.8-27B",
            "global_kv_bytes_per_token": spec.kv_bytes_per_token,
            "state": "local_kv" if name == "muse" else "conv_bf16_and_recurrent_fp32",
            "full_state_bytes_per_checkpoint": spec.state_bytes_per_seq,
            "paths": [
                capacity(spec, n, i, gpu_mib * MIB, cpu_mib * MIB)
                for n in PREFIXES
                for i in INTERVALS
            ],
        }
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    with tempfile.TemporaryDirectory() as root:
        muse_path = Path(root) / "muse"
        build_tiny_muse().save_pretrained(muse_path)
        muse = MuseForCausalLM(load_muse(muse_path, dtype=dtype, device=device))
        qwen_path = save_tiny("qwen3_8", Path(root) / "qwen")
        qwen, _ = load_qwen3_8(qwen_path, dtype, device)
        measurements = {
            name: measure(model, warmup, repeats)
            for name, model in (("muse", muse), ("qwen", qwen))
        }
    return {
        "release_capacity_estimates": estimates,
        "gpu_budget_mib": gpu_mib,
        "cpu_budget_mib": cpu_mib,
        "assumptions": [
            "Prefix excludes any final token required to obtain logits. Tail must be recomputed.",
            "Global KV shared on GPU within each path. State snapshots at every interval.",
            "Budgets exclude weights, live slots, metadata, page overhead and workspaces.",
            "Tiny only: fresh single-request forward, no sampling, preallocated full-state copies.",
            "Break-even estimates use median save per checkpoint and one restore per hit.",
            "No lookup, eviction or splitting overhead. No extrapolation of tiny timings to release.",
        ],
        "tiny_timings": measurements,
        "environment": {
            "device": device,
            "dtype": str(dtype),
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "warmup": warmup,
            "repeats": repeats,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--gpu-mib", type=int, default=1024)
    parser.add_argument("--cpu-mib", type=int, default=4096)
    args = parser.parse_args(argv)
    try:
        report = run(args.device, args.warmup, args.repeats, args.gpu_mib, args.cpu_mib)
    except ValueError as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
