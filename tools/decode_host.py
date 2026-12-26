"""E2k/E2l 單請求主機解碼診斷，沿用 engine/core/engine.py 的實際 step 路徑。

python -m tools.decode_host --model-dir PATH --mode greedy [--device cuda --dtype bf16] [--kernel-detail]
一次程序只跑一種模式。一般計時、逐層計時、Python 與 CUDA trace 分開執行。
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import json
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from engine.frontend.tokenizer import Tokenizer
from tools.common.single_request import (
    build_engine,
    fixed_prompt,
    parse_args,
    sampling_modes,
    validate_run,
)
from tools.engine_profile import CUDA_SYNC_EVENT_NAMES
from tools.phase_profile import _check_step, _measure

_PREFIX = "decode."


_GDN_OPS = ("causal_conv1d", "gdn_decode_step", "rms_norm_gated")
_LAUNCH_APIS = {"cudaLaunchKernel", "cudaLaunchKernelExC"}


def _regions(engine, detail=False):
    """對應 LLMEngine.step 及 Qwen3_8ForCausalLM.forward，保留每一層的編號。"""
    yield "schedule", engine.scheduler, "schedule"
    yield "cache_view", engine.cache, "view"
    yield "forward", engine.model, "forward"
    for i, layer in enumerate(engine.model.layers):
        name = f"layer.{i}"
        yield name, layer, "forward"
        yield name + ".input_norm", layer.input_layernorm, "forward"
        yield name + ".post_norm", layer.post_attention_layernorm, "forward"
        if layer.is_linear:
            yield name + (".gdn_other" if detail else ".gdn"), layer.linear_attn, "forward"
            if detail:
                for op in _GDN_OPS:
                    yield name + "." + op, layer.linear_attn.K, op
        else:
            yield name + ".attention", layer.self_attn, "forward"
        yield name + ".mlp", layer.mlp, "forward"
    if detail:
        yield "final_norm", engine.model.norm, "forward"
    yield "logits", engine.model, "logits"
    yield "sampler", engine, "sampler"
    yield "commit", engine.scheduler, "commit"


def _wrap(name, fn, region):
    def call(*args, **kwargs):
        with region(name):
            return fn(*args, **kwargs)

    return call


@contextmanager
def _instrument(engine, region, detail=False):
    with ExitStack() as stack:
        # 同一個 Kernels 實例由多層共用。只包覆每層自己的副本，避免重複巢狀計時。
        if detail:
            for layer in engine.model.layers:
                if layer.is_linear:
                    module = layer.linear_attn
                    stack.enter_context(patch.object(module, "K", copy.copy(module.K)))
        for name, obj, attr in _regions(engine, detail):
            stack.enter_context(patch.object(obj, attr, _wrap(name, getattr(obj, attr), region)))
        yield


def _part(name):
    if name.startswith("layer.") and name.count(".") == 1:
        return "layer_other"
    if name in ("forward", "step"):
        return name + "_other"
    return name.split(".")[-1]


class _Clock:
    """同步呼叫的巢狀區間。父區間扣除直接子區間，避免重複加總。"""

    def __init__(self):
        self.elapsed = {}
        self.own = {}
        self.stack = []

    @contextmanager
    def region(self, name):
        if name in self.own:
            raise RuntimeError(f"單步內重複呼叫 {name}")
        self.own[name] = 0
        self.stack.append(name)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            duration = time.perf_counter_ns() - start
            self.stack.pop()
            self.elapsed[name] = duration
            self.own[name] += duration
            if self.stack:
                self.own[self.stack[-1]] -= duration

    def report(self, names):
        if set(self.own) != names | {"step"} or sum(self.own.values()) != self.elapsed["step"]:
            raise RuntimeError("解碼步驟區間缺漏或時間不守恆")
        parts = defaultdict(int)
        layers = []
        for name, ns in self.own.items():
            key = _part(name)
            if key == "layer_other":
                layers.append(self.elapsed[name] / 1e6)
            parts[key] += ns
        return {
            "step_ms": self.elapsed["step"] / 1e6,
            "exclusive_ms": {k: v / 1e6 for k, v in parts.items()},
            "layer_inclusive_ms": layers,
        }


@contextmanager
def _decode(engine, ids, params, expected):
    seq = engine.add_request(ids, params)
    try:
        engine.step()
        _check_step(engine, seq, 1)
        yield seq
        validate_run(engine, [seq], "decode", params.max_tokens, expected)
    finally:
        if not seq.finished:
            engine.abort(seq)


def _timed(engine, ids, params, expected, detail=False):
    result = []
    names = {name for name, _, _ in _regions(engine, detail)}

    def region(name):
        return clock.region(name)

    with _decode(engine, ids, params, expected) as seq, _instrument(engine, region, detail):
        for n in range(2, params.max_tokens + 1):
            clock = _Clock()
            cpu_start = time.thread_time_ns()
            with clock.region("step"):
                engine.step()
            cpu_ns = time.thread_time_ns() - cpu_start
            _check_step(engine, seq, n)
            result.append({**clock.report(names), "thread_cpu_ms": cpu_ns / 1e6})
    return result


def _python_replay(engine, ids, params, expected):
    """執行緒 CPU 時間，只列 Python frame 的自身時間與專案內函式。"""
    profiler = cProfile.Profile(timer=time.thread_time)
    with _decode(engine, ids, params, expected) as seq:
        for n in range(2, params.max_tokens + 1):
            profiler.runcall(engine.step)
            _check_step(engine, seq, n)
    root = Path(__file__).resolve().parents[1] / "engine"
    functions = []
    python_ms = builtin_ms = 0.0
    for entry in profiler.getstats():
        code = entry.code
        if isinstance(code, str):
            builtin_ms += entry.inlinetime * 1000
            continue
        python_ms += entry.inlinetime * 1000
        path = Path(code.co_filename)
        if path.is_relative_to(root):
            functions.append(
                {
                    "function": f"{path.relative_to(root)}:{code.co_firstlineno} {code.co_name}",
                    "calls": entry.callcount,
                    "self_ms": entry.inlinetime * 1000,
                }
            )
    return {
        "python_frame_self_ms": python_ms,
        "builtin_self_ms": builtin_ms,
        "engine_top": sorted(functions, key=lambda f: -f["self_ms"])[:10],
    }


def _owner(event):
    """找出 decode.step 內最接近事件的標註。排除 profiler 本身的工作。"""
    parent = event.cpu_parent
    region = None
    while parent is not None:
        if parent.name.startswith(_PREFIX) and region is None:
            region = parent.name.removeprefix(_PREFIX)
        if parent.name == _PREFIX + "step":
            return region
        parent = parent.cpu_parent
    return None


def _sync_report(events, steps):
    """只計 step 內的同步，按最近的區間歸屬，忽略 profiler 自身的同步。"""
    groups = {}
    seen = 0
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        if event.name == _PREFIX + "step":
            seen += 1
        if event.name in CUDA_SYNC_EVENT_NAMES and (region := _owner(event)):
            group = groups.setdefault(region, {"calls": 0, "host_us": 0.0})
            group["calls"] += 1
            group["host_us"] += event.cpu_time_total
    if seen != steps or not groups:
        raise RuntimeError("CUDA trace 缺少 step 或同步事件")
    return groups


def _launch_report(events, expected_calls):
    """計數 CUDA runtime 呼叫。裝置時間只取關聯到主機事件的 kernel，排除記憶體操作。"""
    groups = {}
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        owner = _owner(event)
        if owner is None and event.name != _PREFIX + "step":
            continue
        marker = event.name.startswith(_PREFIX)
        key = _part(event.name.removeprefix(_PREFIX) if marker else owner)
        group = groups.setdefault(
            key,
            {
                "regions": 0,
                "aten_calls": 0,
                "launches": 0,
                "launch_host_us": 0.0,
                "kernels": 0,
                "kernel_us": 0.0,
            },
        )
        if marker:
            group["regions"] += 1
            continue
        if event.name.startswith("aten::"):
            group["aten_calls"] += 1
        if event.name in _LAUNCH_APIS:
            group["launches"] += 1
            group["launch_host_us"] += event.cpu_time_total
        for kernel in event.kernels:
            if not kernel.name.lower().startswith(("memcpy", "memset")):
                group["kernels"] += 1
                group["kernel_us"] += kernel.duration
    for key, count in expected_calls.items():
        g = groups.get(key)
        if not g or g["regions"] != count or not g["launches"] or g["kernel_us"] <= 0:
            raise RuntimeError(f"{key} 缺少完整的 CUDA 重播紀錄")
    for key, g in groups.items():
        if g["launches"] != g["kernels"]:
            raise RuntimeError(f"{key} CUDA 啟動與關聯 kernel 數不一致")
    return groups


def _cuda_replay(engine, ids, params, expected, detail=False):
    def region(name):
        return record_function(_PREFIX + name)

    with _decode(engine, ids, params, expected) as seq, _instrument(engine, region, detail):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for n in range(2, params.max_tokens + 1):
                with region("step"):
                    engine.step()
                _check_step(engine, seq, n)
            torch.cuda.synchronize()
    events = prof.events()
    steps = params.max_tokens - 1
    syncs = _sync_report(events, steps)
    if not detail:
        return syncs, None
    layers = engine.model.layers
    gdn_count = steps * sum(layer.is_linear for layer in layers)
    counts = {op: gdn_count for op in _GDN_OPS} if gdn_count else {}
    counts.update(input_norm=steps * len(layers), post_norm=steps * len(layers), final_norm=steps)
    return syncs, _launch_report(events, counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.decode_host")
    parser.add_argument("--mode", choices=("greedy", "sample"), required=True)
    parser.add_argument(
        "--kernel-detail",
        action="store_true",
        help="拆解 GDN、RMSNorm，在 CUDA 重播中統計 kernel 啟動與關聯裝置時間",
    )
    args = parse_args(argv, parser)
    if args.max_tokens < 2:
        parser.error("解碼量測至少需要 2 個輸出 token")
    _, ids = fixed_prompt(Tokenizer(args.model_dir), args.prompt_tokens)
    engine = build_engine(args)
    params = dict(sampling_modes(args))[args.mode]
    cuda = args.device == "cuda"
    expected = None
    for _ in range(args.warmup):
        seqs = engine.generate([ids], params)
        expected = validate_run(engine, seqs, args.mode, args.max_tokens, expected)
    baseline = []
    for _ in range(args.repeats):
        expected, sample = _measure(engine, ids, params, args.mode, expected, cuda)
        baseline.append(sample["decode_steps_ms"])
    timed = [_timed(engine, ids, params, expected, args.kernel_detail) for _ in range(args.repeats)]
    python_replay = _python_replay(engine, ids, params, expected)
    syncs, launches = (
        _cuda_replay(engine, ids, params, expected, args.kernel_detail) if cuda else (None, None)
    )
    report = {
        "mode": args.mode,
        "device": args.device,
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "layer_types": list(engine.model.cfg.layer_types),
        "baseline_steps_ms": baseline,
        "timed_steps": timed,
        "python_replay": python_replay,
        "cuda_sync_replay": syncs,
    }
    if args.kernel_detail:
        report["cuda_launch_replay"] = launches
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
