"""Synthetic MoE microbenchmark. Timing excludes router, weights and tokenization.

python -m tools.m7.moe_bench --device cpu --output work/m7/moe.json
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from engine.moe.grouped import moe_grouped
from engine.moe.reference import ExpertBank, moe_reference
from engine.moe.router import Routes, route


def _fixture(tokens, device, dtype):
    seed = torch.Generator().manual_seed(17)

    def rand(*shape):
        return (torch.randn(*shape, generator=seed) * 0.125).to(device=device, dtype=dtype)

    def bank(count):
        return ExpertBank(rand(count, 128, 64), rand(count, 64, 128), rand(count, 128, 64))

    x = rand(tokens, 64)
    experts, shared = bank(8), bank(1)
    baseline = route(x, rand(8, 64), torch.zeros(8, device=device), top_k=2)
    # Send most tokens to the same two experts. Keep some rare assignments.
    ids = baseline.indices.clone()
    ids[: tokens * 7 // 8] = torch.tensor([0, 1], device=device)
    return x, experts, shared, {"router": baseline, "skew": Routes(ids, baseline.weights)}


@torch.inference_mode()
def run(device: str = "cpu", tokens: int = 128, repeats: int = 5):
    if not 8 <= tokens <= 4096 or not 1 <= repeats <= 100:
        raise ValueError("expected 8..4096 tokens and 1..100 repeats")
    if device not in ("cpu", "cuda") or (
        device == "cuda"
        and (
            not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        )
    ):
        raise ValueError("expected CPU or CUDA with native BF16")
    cuda = device == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    tolerance = 0.015625 if cuda else 1e-5
    x, experts, shared, cases = _fixture(tokens, device, dtype)
    results = {}
    for label, routes in cases.items():
        counts = torch.bincount(routes.indices.flatten(), minlength=len(experts))
        packed = int(counts.max() * counts.count_nonzero())
        timings = {"reference": [], "grouped": []}
        peaks = {k: None for k in timings}
        errors = []
        passed = True
        methods = [("reference", moe_reference), ("grouped", moe_grouped)]
        for i in range(repeats + 1):
            values = {}
            for name, method in methods if i % 2 == 0 else methods[::-1]:
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                start = perf_counter_ns()
                values[name] = method(x, routes, experts, shared)
                if cuda:
                    torch.cuda.synchronize()
                ms = (perf_counter_ns() - start) / 1e6
                if i:
                    timings[name].append(ms)
                    if cuda:
                        peaks[name] = max(
                            peaks[name] or 0, torch.cuda.max_memory_allocated() - base
                        )
            ref, group = values["reference"], values["grouped"]
            if not torch.isfinite(ref).all() or not torch.isfinite(group).all():
                raise ValueError("nonfinite MoE output")
            errors.append(float((ref.float() - group.float()).abs().max()))
            passed &= torch.allclose(group, ref, atol=tolerance, rtol=tolerance)
        med = {k: median(v) for k, v in timings.items()}
        results[label] = dict(
            passed=passed,
            counts=counts.tolist(),
            assignments=routes.indices.numel(),
            padded_rows=packed,
            unused_rows=packed - routes.indices.numel(),
            max_abs=max(errors),
            milliseconds=timings,
            median_ms=med,
            peak_increment_bytes=peaks,
            speedup=med["reference"] / med["grouped"] if passed else None,
        )
    return dict(
        passed=all(r["passed"] for r in results.values()),
        device=device,
        dtype=str(dtype),
        gpu=torch.cuda.get_device_name() if cuda else None,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        seed=17,
        tokens=tokens,
        experts=8,
        top_k=2,
        hidden=64,
        intermediate=128,
        warmup=1,
        repeats=repeats,
        atol=tolerance,
        rtol=tolerance,
        cases=results,
        limits="Decoded synthetic weights only, including shared path. Excludes router and tokenization. No end-to-end throughput or release claim.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("work/m7/moe.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.device, args.tokens, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
