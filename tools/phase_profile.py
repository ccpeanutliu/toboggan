"""單一請求的 prefill 與 decode 診斷。逐步計時與 profiler 重播分開執行。

python -m tools.phase_profile --model-dir PATH [--device cpu|cuda] [--dtype fp32|bf16] [--record-shapes] [--mode greedy|sample]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from time import monotonic
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from engine.core.engine import LLMEngine
from engine.core.sequence import Sequence
from engine.frontend.tokenizer import Tokenizer
from tools.common.single_request import (
    build_engine,
    fixed_prompt,
    parse_args,
    sampling_modes,
    validate_run,
)
from tools.engine_profile import CUDA_SYNC_EVENT_NAMES, _extract_profile_metrics


def _check_step(engine: LLMEngine, seq: Sequence, n: int) -> None:
    if seq.error is not None:
        raise RuntimeError(f"第 {n} 步生成失敗") from seq.error
    if (
        not engine.last_step_ran
        or len(engine.last_batch) != 1
        or engine.last_batch[0] is not seq
        or seq.num_preemptions
        or len(seq.output_ids) != n
        or seq.finished != (n == seq.sampling.max_tokens)
    ):
        raise RuntimeError(f"第 {n} 步未依預期產生單一 token")


def _measure(engine, ids, params, mode, expected, cuda):
    if cuda:
        torch.cuda.synchronize()
    seq = engine.add_request(ids, params)
    # Sampler 回傳主機整數。與 AsyncEngine 一樣在 step 返回時讀取時鐘，
    # 不在各步之間插入額外裝置同步。首次排程時間由引擎本身記錄。
    start = monotonic()
    engine.step()
    first = monotonic()
    _check_step(engine, seq, 1)
    scheduled = engine.last_batch_scheduled_at
    if scheduled is None or not start <= scheduled <= first:
        raise RuntimeError("首次排程時間不在 prefill 步驟內")
    decode_ms = []
    for n in range(2, params.max_tokens + 1):
        before = monotonic()
        engine.step()
        elapsed = monotonic() - before
        _check_step(engine, seq, n)
        decode_ms.append(elapsed * 1000)
    output = validate_run(engine, [seq], mode, params.max_tokens, expected)
    return output, {
        "prefill_step_ms": (first - start) * 1000,
        "schedule_ms": (scheduled - start) * 1000,
        "scheduled_to_first_ms": (first - scheduled) * 1000,
        "decode_steps_ms": decode_ms,
    }


def _annotate(name, fn):
    def call(*args, **kwargs):
        with record_function(name):
            return fn(*args, **kwargs)

    return call


def _inside_step(event) -> bool:
    # profiler 自己在退出時也會同步，只計入 step 主機範圍內的同步。
    parent = event.cpu_parent
    while parent is not None:
        if parent.name == "engine.step":
            return True
        parent = parent.cpu_parent
    return False


def _phase_metrics(prof, phase: str, steps: int, cuda: bool) -> dict:
    metrics = _extract_profile_metrics(prof, phase, cuda)
    if metrics["sampler_calls"] != steps:
        raise RuntimeError(f"{phase} 取樣次數與步數不符")
    host = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CPU]
    for key in ("forward", "logits"):
        events = [e for e in host if e.name == f"engine.{key}"]
        if len(events) != steps:
            raise RuntimeError(f"{phase} {key} 次數與步數不符")
        metrics[f"{key}_cpu_us"] = sum(e.cpu_time_total for e in events)
    own_us = defaultdict(float)
    for event in host:
        if event.name.startswith("aten::"):
            own_us[event.name] += event.self_cpu_time_total
    metrics["top_aten_self_cpu_us"] = [
        {"name": name, "us": us}
        for name, us in sorted(own_us.items(), key=lambda item: (-item[1], item[0]))[:5]
    ]
    metrics["steps"] = steps
    metrics["cuda_sync_cpu_us"] = None
    if cuda:
        syncs = [e for e in host if e.name in CUDA_SYNC_EVENT_NAMES and _inside_step(e)]
        metrics["cuda_sync_calls"] = len(syncs)
        metrics["cuda_sync_cpu_us"] = sum(e.cpu_time_total for e in syncs)
    return metrics


def _matrix_metrics(prof, cuda: bool) -> list[dict]:
    """依 mm 實際輸入形狀彙整。只讀主機運算的關聯時間，以免重算裝置事件。"""
    rows = []
    for op in prof.key_averages(group_by_input_shape=True):
        if op.device_type != torch.autograd.DeviceType.CPU or op.key != "aten::mm":
            continue
        shapes = op.input_shapes
        if (
            not shapes
            or len(shapes) != 2
            or any(len(shape) != 2 for shape in shapes)
            or shapes[0][1] != shapes[1][0]
        ):
            raise RuntimeError("aten::mm 缺少有效的二維輸入形狀")
        if cuda and op.self_device_time_total <= 0:
            raise RuntimeError(f"aten::mm {shapes} 缺少 CUDA 裝置計時")
        rows.append(
            {
                "input_shapes": shapes,
                "calls": op.count,
                "self_cpu_us": op.self_cpu_time_total,
                "self_cuda_us": op.self_device_time_total if cuda else None,
            }
        )
    if not rows:
        raise RuntimeError("重播未收集到 aten::mm")
    key = "self_cuda_us" if cuda else "self_cpu_us"
    return sorted(rows, key=lambda row: (-row[key], row["input_shapes"]))


def _replay(engine, ids, params, mode, expected, cuda, *, record_shapes=False):
    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)
    seq = engine.add_request(ids, params)
    phases = {}
    batches = []
    forward = engine.model.forward

    def trace_forward(batch, cache):
        batches.append(batch.is_prefill)
        with record_function("engine.forward"):
            return forward(batch, cache)

    # 兩段各用獨立 trace，避免以 CUDA kernel 的執行時間猜測是哪一步發起的。
    with ExitStack() as stack:
        # 若第一段 trace 的彙整失敗，仍須歸還尚在 decode 佇列內的 cache。
        stack.callback(engine.abort, seq)
        stack.enter_context(patch.object(engine.model, "forward", trace_forward))
        for obj, attr in ((engine.model, "logits"), (engine, "sampler")):
            stack.enter_context(
                patch.object(obj, attr, _annotate(f"engine.{attr}", getattr(obj, attr)))
            )
        for phase, indices in (
            ("prefill", range(1, 2)),
            ("decode", range(2, params.max_tokens + 1)),
        ):
            if not indices:
                phases[phase] = None
                continue
            if cuda:
                torch.cuda.synchronize()
            with profile(activities=activities, record_shapes=record_shapes) as prof:
                for n in indices:
                    with record_function("engine.step"):
                        engine.step()
                    _check_step(engine, seq, n)
                if cuda:
                    torch.cuda.synchronize()
            phases[phase] = _phase_metrics(prof, phase, len(indices), cuda)
            if record_shapes:
                phases[phase]["mm_by_shape"] = _matrix_metrics(prof, cuda)
    if batches != [True] + [False] * (params.max_tokens - 1):
        raise RuntimeError("重播 batch 並非一次 prefill 後接逐步 decode")
    validate_run(engine, [seq], mode, params.max_tokens, expected)
    return phases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.phase_profile")
    parser.add_argument(
        "--record-shapes",
        action="store_true",
        help="依輸入形狀彙整 aten::mm，會增加重播的記憶體用量",
    )
    parser.add_argument(
        "--mode",
        choices=("greedy", "sample"),
        help="只量一種模式。比較兩種模式時請分別啟動新程序，以免前一次重播影響後續數據。",
    )
    args = parse_args(argv, parser)
    _, ids = fixed_prompt(Tokenizer(args.model_dir), args.prompt_tokens)
    engine = build_engine(args)
    cuda = args.device == "cuda"
    pending = []
    for mode, params in sampling_modes(args):
        if args.mode is not None and mode != args.mode:
            continue
        expected = None
        for _ in range(args.warmup):
            seqs = engine.generate([ids], params)
            expected = validate_run(engine, seqs, mode, params.max_tokens, expected)
        samples = []
        for _ in range(args.repeats):
            expected, sample = _measure(engine, ids, params, mode, expected, cuda)
            samples.append(sample)
        pending.append((mode, params, samples, expected))

    # profiler 的收尾可能改變後續耗時。先完成全部未開 profiler 的計時。
    rows = []
    for mode, params, samples, expected in pending:
        replay = _replay(
            engine, ids, params, mode, expected, cuda, record_shapes=args.record_shapes
        )
        rows.append({"mode": mode, "samples": samples, "replay": replay})
    report = {
        "device": args.device,
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "rows": rows,
    }
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
