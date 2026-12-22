"""量測單一合成 decode step 的 cache、SDPA 與最後同步等待。

沿用 tools.cache_gather.decode_case 和 engine.kernels.reference.attention.attention
（該模組依 transformers 5.27.0 的 sdpa_attention_forward 實作）。一次只算最後一個
token，排除 prefill、模型投影、取樣與輸出驗證。零 query 讓所有位置等權重，
可直接用等差數列平均值核對結果。

python -m tools.cache_decode_profile --device cpu --contexts 16 128 512
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from engine.kernels.reference.attention import attention
from tools.cache_gather import decode_case


def _validate_samples(warmup: int, repeats: int) -> None:
    for name, value, lower in (("warmup", warmup, 0), ("repeats", repeats, 1)):
        if type(value) is not int or not lower <= value <= 1000:
            raise ValueError(f"{name} 必須是 {lower} 到 1000 的整數")


@torch.inference_mode()
def measure_step(
    context: int,
    block_size: int,
    fragmented: bool,
    *,
    device: str = "cpu",
    warmup: int = 2,
    repeats: int = 7,
) -> dict:
    """時間為主機時鐘的中位數。CUDA 分段可能含內部同步，不能當成 kernel 耗時。"""
    _validate_samples(warmup, repeats)
    cache_times, sdpa_times, waits, steps = [], [], [], []
    max_error = 0.0
    cuda = device == "cuda"
    with decode_case(context, block_size, fragmented, device=device) as (cm, batch, k, v):
        q = torch.zeros_like(k)
        width = k.numel()
        expected = -(
            torch.arange(width, device=device, dtype=k.dtype).view_as(k) + (context - 1) * width / 2
        )
        scale = q.shape[-1] ** -0.5
        for i in range(warmup + repeats):
            if cuda:
                torch.cuda.synchronize(cm.device)
            start = time.perf_counter_ns()
            view = cm.view(batch)
            keys, values = view.append_kv(0, 0, k, v)
            cache_end = time.perf_counter_ns()
            out = attention(q, keys, values, scale=scale, q_start=context - 1)
            sdpa_end = time.perf_counter_ns()
            if cuda:
                torch.cuda.synchronize(cm.device)
            end = time.perf_counter_ns() if cuda else sdpa_end
            view.forward_done([1])

            if out.shape != expected.shape or not torch.allclose(
                out, expected, rtol=2e-5, atol=1e-5
            ):
                raise RuntimeError("SDPA 輸出不符合 V 的等權平均")
            max_error = max(max_error, (out - expected).abs().max().item())
            if i >= warmup:
                cache_times.append(cache_end - start)
                sdpa_times.append(sdpa_end - cache_end)
                steps.append(end - start)
                if cuda:
                    waits.append(end - sdpa_end)
    return {
        "device": device,
        "context": context,
        "block_size": block_size,
        "fragmented": fragmented,
        "warmup": warmup,
        "repeats": repeats,
        "max_abs_error": max_error,
        "cache_median_ns": statistics.median(cache_times),
        "sdpa_median_ns": statistics.median(sdpa_times),
        "cuda_wait_median_ns": statistics.median(waits) if waits else None,
        "step_median_ns": statistics.median(steps),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--contexts", nargs="+", type=int, default=[16, 128, 512])
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args(argv)
    try:
        _validate_samples(args.warmup, args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    if not all(1 <= n <= 65536 for n in args.contexts):
        parser.error("contexts 必須介於 1 到 65536")
    if not 1 <= args.block_size <= 1024:
        parser.error("block-size 必須介於 1 到 1024")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("此環境沒有可用的 CUDA 裝置")
    rows = [
        measure_step(
            context,
            args.block_size,
            fragmented,
            device=args.device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        for context in args.contexts
        for fragmented in (False, True)
    ]
    report = {
        "device": args.device,
        "synthetic": True,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "timing": "Host wall time in ns. Step includes final CUDA wait. Sections may include "
        "internal synchronization and do not measure CUDA kernel durations.",
        "rows": rows,
    }
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
