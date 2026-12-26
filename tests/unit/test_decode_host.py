"""E2k 驗證 decode 主機切分、重播隔離與錯誤處理。"""

import json
from types import SimpleNamespace

import pytest
import torch

from engine.core.sequence import SamplingParams
from tools import decode_host as host


def _args(path, mode="greedy", n=3):
    return [
        "--model-dir",
        str(path),
        "--mode",
        mode,
        "--max-tokens",
        str(n),
        "--prompt-tokens",
        "5",
        "--warmup",
        "0",
        "--repeats",
        "2",
        "--seed",
        "0",
    ]


@pytest.mark.parametrize(("mode", "n"), [("greedy", 2), ("sample", 4)])
def test_cpu_passes_are_separate(tiny_qwen3_8, monkeypatch, capsys, mode, n):
    calls = []

    def record(name, fn):
        def wrapped(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return wrapped

    for name in ("_measure", "_timed", "_python_replay"):
        monkeypatch.setattr(host, name, record(name, getattr(host, name)))

    def forbidden(*args):
        pytest.fail("CPU 量測不應等待 CUDA")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    assert host.main(_args(tiny_qwen3_8, mode, n)) == 0
    assert calls == ["_measure", "_measure", "_timed", "_timed", "_python_replay"]
    raw = capsys.readouterr().out
    assert str(tiny_qwen3_8) not in raw and "output_ids" not in raw
    result = json.loads(raw)
    assert result["mode"] == mode
    assert result["cuda_sync_replay"] is None
    assert result["python_replay"]["engine_top"]
    assert result["python_replay"]["python_frame_self_ms"] > 0
    assert len(result["baseline_steps_ms"]) == len(result["timed_steps"]) == 2
    for base, timed in zip(result["baseline_steps_ms"], result["timed_steps"], strict=True):
        assert len(base) == len(timed) == n - 1
        for step in timed:
            parts = step["exclusive_ms"]
            assert {
                "schedule",
                "cache_view",
                "gdn",
                "attention",
                "mlp",
                "logits",
                "input_norm",
                "post_norm",
                "sampler",
                "commit",
            } <= parts.keys()
            assert min(parts.values()) >= 0
            assert sum(parts.values()) == pytest.approx(step["step_ms"])
            assert len(step["layer_inclusive_ms"]) == len(result["layer_types"])
            assert sum(step["layer_inclusive_ms"]) == pytest.approx(
                sum(
                    parts[key]
                    for key in ("input_norm", "post_norm", "gdn", "attention", "mlp", "layer_other")
                )
            )
            assert step["thread_cpu_ms"] >= 0


def test_nested_spans_exclude_children(monkeypatch):
    clock = host._Clock()
    ticks = iter(t * 1_000_000 for t in (0, 2, 3, 4, 6, 8, 9, 10))
    monkeypatch.setattr(host.time, "perf_counter_ns", ticks.__next__)
    with (
        clock.region("step"),
        clock.region("forward"),
        clock.region("layer.0"),
        clock.region("layer.0.gdn"),
    ):
        pass
    report = clock.report({"forward", "layer.0", "layer.0.gdn"})
    assert report["step_ms"] == 10
    assert report["exclusive_ms"] == {
        "step_other": 3,
        "forward_other": 2,
        "layer_other": 3,
        "gdn": 2,
    }
    assert report["layer_inclusive_ms"] == [5]
    with pytest.raises(RuntimeError, match="缺漏"):
        clock.report({"schedule"})


def test_sync_uses_innermost_region_only():
    def event(name, parent=None, device=torch.autograd.DeviceType.CPU):
        return SimpleNamespace(name=name, cpu_parent=parent, cpu_time_total=3.0, device_type=device)

    step = event("decode.step")
    inner = event("decode.layer.1.gdn", event("decode.forward", step))
    sync = event("cudaStreamSynchronize", event("aten::item", inner))
    events = [
        step,
        sync,
        sync,
        event("cudaDeviceSynchronize", step),
        event("cudaDeviceSynchronize"),
        event("cudaStreamSynchronize", event("decode.sampler")),
        event("cudaStreamSynchronize", inner, torch.autograd.DeviceType.CUDA),
    ]
    assert host._sync_report(events, 1) == {
        "layer.1.gdn": {"calls": 2, "host_us": 6.0},
        "step": {"calls": 1, "host_us": 3.0},
    }
    with pytest.raises(RuntimeError):
        host._sync_report(events, 2)
    with pytest.raises(RuntimeError):
        host._sync_report([step], 1)


def test_failure_restores_methods_and_cache(tiny_qwen3_8, monkeypatch):
    args = host.parse_args(["--model-dir", str(tiny_qwen3_8)], "test")
    engine = host.build_engine(args)
    originals = [(obj, attr, getattr(obj, attr)) for _, obj, attr in host._regions(engine)]

    def fail(*args):
        raise RuntimeError("stop trace")

    monkeypatch.setattr(host._Clock, "report", fail)
    with pytest.raises(RuntimeError, match="stop trace"):
        host._timed(engine, [1], SamplingParams(temperature=0, ignore_eos=True, max_tokens=4), [])
    for obj, attr, method in originals:
        assert getattr(obj, attr) == method
    assert not engine.has_unfinished()
    engine.cache.check_idle()


def test_mismatch_never_emits_report(tiny_qwen3_8, monkeypatch, capsys):
    measure = host._measure

    def mismatch(*args):
        ids, sample = measure(*args)
        return [-1] * len(ids), sample

    monkeypatch.setattr(host, "_measure", mismatch)
    args = _args(tiny_qwen3_8)
    args[args.index("--repeats") + 1] = "1"
    with pytest.raises(RuntimeError, match="輸出 token IDs"):
        host.main(args)
    assert capsys.readouterr().out == ""


def test_prefill_only_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        host.main(_args(tmp_path, n=1))
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_cpu_kernel_detail(tiny_qwen3_8, capsys):
    assert host.main([*_args(tiny_qwen3_8), "--kernel-detail"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cuda_launch_replay"] is None
    assert report["cuda_sync_replay"] is None
    for steps in report["timed_steps"]:
        for step in steps:
            parts = step["exclusive_ms"]
            assert "gdn" not in parts
            for key in (
                "causal_conv1d",
                "gdn_decode_step",
                "rms_norm_gated",
                "gdn_other",
                "input_norm",
                "post_norm",
                "final_norm",
            ):
                assert parts[key] > 0
            assert sum(parts.values()) == pytest.approx(step["step_ms"])
            layers = (
                "layer_other",
                "gdn_other",
                "causal_conv1d",
                "gdn_decode_step",
                "rms_norm_gated",
                "attention",
                "input_norm",
                "post_norm",
                "mlp",
            )
            assert sum(parts[k] for k in layers) == pytest.approx(sum(step["layer_inclusive_ms"]))


def test_kernel_detail_restores_shared_table(tiny_qwen3_8):
    args = host.parse_args(["--model-dir", str(tiny_qwen3_8)], "test")
    engine = host.build_engine(args)
    modules = [layer.linear_attn for layer in engine.model.layers if layer.is_linear]
    orig = engine.model.K
    fn = orig.causal_conv1d
    with pytest.raises(RuntimeError, match="abort trace"):
        with host._instrument(engine, host._Clock().region, detail=True):
            assert len({id(m.K) for m in modules}) == len(modules)
            assert all(m.K is not orig for m in modules)
            assert orig.causal_conv1d is fn
            raise RuntimeError("abort trace")
    assert all(m.K is orig for m in modules)
    assert orig.causal_conv1d is fn


def _launch_events():
    def event(name, parent=None, kernels=(), device=torch.autograd.DeviceType.CPU):
        return SimpleNamespace(
            name=name, cpu_parent=parent, cpu_time_total=5.0, kernels=kernels, device_type=device
        )

    step = event("decode.step")
    layer = event("decode.layer.2", step)
    gdn = event("decode.layer.2.gdn_other", layer)
    region = event("decode.layer.2.gdn_decode_step", gdn)
    op = event(
        "aten::mul",
        region,
        [
            SimpleNamespace(name="mul", duration=3.0),
            SimpleNamespace(name="Memcpy DtoH", duration=50.0),
            SimpleNamespace(name="Memset", duration=12.0),
        ],
    )
    return [
        step,
        layer,
        gdn,
        region,
        op,
        event("cudaLaunchKernel", op),
        event("cudaLaunchKernel", device=torch.autograd.DeviceType.CUDA),
        event("cudaLaunchKernel"),
        event("cudaStreamSynchronize", region),
    ]


def test_launch_attribution_excludes_duplicates_and_outer_events():
    groups = host._launch_report(_launch_events(), {"gdn_decode_step": 1})
    assert groups["gdn_decode_step"] == {
        "regions": 1,
        "aten_calls": 1,
        "launches": 1,
        "launch_host_us": 5,
        "kernels": 1,
        "kernel_us": 3,
    }
    assert groups["layer_other"]["launches"] == groups["gdn_other"]["kernels"] == 0
    assert sum(g["launches"] for g in groups.values()) == 1


@pytest.mark.parametrize("fault", ["count", "kernel", "launch", "duplicate"])
def test_incomplete_kernel_trace_fails(fault):
    events = _launch_events()
    if fault == "kernel":
        events[4].kernels = []
    if fault == "launch":
        events.pop(5)
    if fault == "duplicate":
        events.append(events[5])
    with pytest.raises(RuntimeError, match="CUDA"):
        host._launch_report(events, {"gdn_decode_step": 2 if fault == "count" else 1})
