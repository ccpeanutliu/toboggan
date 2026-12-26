"""M3.5-E2g 離線單一請求 token-to-token 延遲與 torch.profiler 診斷工具。

本工具僅供本機離線診斷使用（非 HTTP 服務、非效能 benchmark 宣稱），重複使用既有的
引擎元件與流程，不修改引擎、不下載模型權重、不新增外部相依：

    python -m tools.engine_profile --model-dir PATH [--device cpu|cuda] [--dtype fp32|bf16]

參考本機原始碼：
- engine/core/engine.py（EngineConfig、LLMEngine）
- engine/core/sampler.py（Sampler）
- engine/core/scheduler.py（SchedulerConfig）
- engine/core/sequence.py（SamplingParams、Sequence）
- engine/loader/safetensors.py（load_qwen3_8）
- tools/m2_invariance.py（離線載入、LLMEngine 設定與 cache.check_idle() 檢查模式）
"""

from __future__ import annotations

import json
import statistics
import sys
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from tools.common.single_request import (
    build_engine,
    measure_direct,
    parse_args,
    sampling_modes,
    validate_run,
)

SAMPLER_EVENT_NAME = "engine.sampler"
SDPA_EVENT_NAME = "aten::scaled_dot_product_attention"
ITEM_EVENT_NAME = "aten::item"
CUDA_SYNC_EVENT_NAMES = frozenset({"cudaStreamSynchronize", "cudaDeviceSynchronize"})
MAX_KERNEL_NAME_LEN = 160


def _make_synthetic_prompt(prompt_tokens: int, vocab_size: int, seed: int) -> list[int]:
    """以純算術產生詞表範圍內的確定性合成 prompt token IDs，不變更全域 RNG。"""
    if vocab_size <= 0:
        raise RuntimeError(f"模型詞表大小無效：{vocab_size}")
    return [(seed + i * 31 + 1) % vocab_size for i in range(prompt_tokens)]


class _ProfiledSampler:
    """僅在 profiler 重播期間短暫包覆 engine.sampler 的可呼叫物件（見 engine/core/sampler.py）。"""

    def __init__(self, sampler: Any, label: str = SAMPLER_EVENT_NAME) -> None:
        self._sampler = sampler
        self._label = label

    def __call__(self, logits: torch.Tensor, seqs: list[Any]) -> list[int]:
        with record_function(self._label):
            return self._sampler(logits, seqs)


def _truncate_kernel_name(name: str) -> str:
    """限制過長的 CUDA kernel 名稱，避免輸出報告膨脹。"""
    if len(name) <= MAX_KERNEL_NAME_LEN:
        return name
    return f"{name[: MAX_KERNEL_NAME_LEN - 3]}..."


def _extract_profile_metrics(prof: profile, mode: str, is_cuda: bool) -> dict[str, Any]:
    """從 torch.profiler.profile 擷取 sampler、SDPA、aten::item 與 CUDA 裝置事件指標。"""
    # record_function 在 CUDA 也會留下同名註記。呼叫次數只計主機事件。
    averages = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CPU]
    sampler_calls = sum(int(e.count) for e in averages if e.key == SAMPLER_EVENT_NAME)
    sampler_cpu_us = sum(float(e.cpu_time_total) for e in averages if e.key == SAMPLER_EVENT_NAME)
    sdpa_calls = sum(int(e.count) for e in averages if e.key == SDPA_EVENT_NAME)
    sdpa_cpu_us = sum(float(e.cpu_time_total) for e in averages if e.key == SDPA_EVENT_NAME)
    item_calls = sum(int(e.count) for e in averages if e.key == ITEM_EVENT_NAME)

    if not is_cuda:
        return {
            "sampler_calls": sampler_calls,
            "sampler_cpu_us": sampler_cpu_us,
            "sdpa_calls": sdpa_calls,
            "sdpa_cpu_us": sdpa_cpu_us,
            "item_calls": item_calls,
            "cuda_sync_calls": None,
            "cuda_events": None,
            "cuda_kernel_us": None,
            "cuda_top_kernels": None,
        }

    cuda_sync_calls = sum(int(e.count) for e in averages if e.key in CUDA_SYNC_EVENT_NAMES)
    cuda_device_events = [
        evt for evt in prof.events() if evt.device_type == torch.autograd.DeviceType.CUDA
    ]
    kernel_us_by_name: dict[str, float] = {}
    kernel_event_count = 0
    for evt in cuda_device_events:
        lower_name = evt.name.lower()
        if evt.is_user_annotation or "memcpy" in lower_name or "memset" in lower_name:
            continue
        dur_us = float(evt.time_range.elapsed_us())
        kernel_us_by_name[evt.name] = kernel_us_by_name.get(evt.name, 0.0) + dur_us
        kernel_event_count += 1

    if kernel_event_count == 0:
        raise RuntimeError(
            f"{mode} 在 CUDA 模式下未收集到任何裝置 kernel 事件（排除註記與 Memcpy/Memset 後為 0）"
        )

    top_kernels = [
        {"name": _truncate_kernel_name(name), "cuda_us": dur_us}
        for name, dur_us in sorted(kernel_us_by_name.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]
    return {
        "sampler_calls": sampler_calls,
        "sampler_cpu_us": sampler_cpu_us,
        "sdpa_calls": sdpa_calls,
        "sdpa_cpu_us": sdpa_cpu_us,
        "item_calls": item_calls,
        "cuda_sync_calls": cuda_sync_calls,
        "cuda_events": len(cuda_device_events),
        "cuda_kernel_us": sum(kernel_us_by_name.values()),
        "cuda_top_kernels": top_kernels,
    }


def _run_mode(
    engine: Any,
    prompt_ids: list[int],
    mode: str,
    params: Any,
    *,
    warmup: int,
    repeats: int,
    max_tokens: int,
    is_cuda: bool,
) -> dict[str, Any]:
    """執行單一取樣模式的暖身、計時重複與獨立 profiler 重播。"""
    samples_ns, expected_ids = measure_direct(
        engine, prompt_ids, mode, params, warmup=warmup, repeats=repeats, is_cuda=is_cuda
    )

    activities = [ProfilerActivity.CPU]
    if is_cuda:
        activities.append(ProfilerActivity.CUDA)

    original_sampler = engine.sampler
    engine.sampler = _ProfiledSampler(original_sampler)
    try:
        with profile(activities=activities) as prof:
            seqs = engine.generate([prompt_ids], params)
            if is_cuda:
                torch.cuda.synchronize()
    finally:
        engine.sampler = original_sampler

    validate_run(engine, seqs, mode, max_tokens, expected_ids)
    prof_metrics = _extract_profile_metrics(prof, mode, is_cuda)

    if prof_metrics["sampler_calls"] != max_tokens:
        raise RuntimeError(f"{mode} 的 sampler 呼叫次數與生成 token 數不符")

    median_ns = float(statistics.median(samples_ns))
    return {
        "mode": mode,
        "generated_tokens": max_tokens,
        "repeats": repeats,
        "request_median_ns": median_ns,
        "request_min_ns": min(samples_ns),
        "request_max_ns": max(samples_ns),
        "token_median_ns": median_ns / max_tokens,
        **prof_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI 進入點：載入本機模型、執行 greedy 與 sample 診斷並輸出單一 JSON 物件。"""
    args = parse_args(argv, "python -m tools.engine_profile")
    engine = build_engine(args)
    prompt_ids = _make_synthetic_prompt(args.prompt_tokens, engine.model.cfg.vocab_size, args.seed)
    is_cuda = args.device == "cuda"
    rows = [
        _run_mode(
            engine,
            prompt_ids,
            mode,
            params,
            warmup=args.warmup,
            repeats=args.repeats,
            max_tokens=args.max_tokens,
            is_cuda=is_cuda,
        )
        for mode, params in sampling_modes(args)
    ]

    report = {
        "device": args.device,
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "notes": {
            "overlapping_attribution": (
                "key_averages() 的 cpu_time_total 為含子事件的累計時間，"
                "engine.sampler 與內部 aten op（如 aten::item）的時間會重疊，不可直接相加。"
            ),
            "host_waits": ("CPU 時間可能包含主機端等待 CUDA stream 同步或 kernel 排程的等待時間。"),
            "profiler_overhead": (
                "torch.profiler 於獨立重播中執行，會帶來額外紀錄開銷，"
                "不計入未開啟 profiler 的 request_median_ns 延遲樣本。"
            ),
            "sum_not_elapsed": (
                "cuda_kernel_us 為各裝置 kernel 耗時總和而非實際經過的牆鐘時間，"
                "且本輸出為離線單一請求診斷，非效能 benchmark 宣稱。"
            ),
        },
        "rows": rows,
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
