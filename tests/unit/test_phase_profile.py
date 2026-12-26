"""E2i 逐步計時邊界、獨立重播與錯誤路徑。"""

import json
from types import SimpleNamespace

import pytest
import torch

from engine.core.sequence import SamplingParams
from tools import phase_profile as phase


def _args(path, n):
    return [
        "--model-dir",
        str(path),
        "--prompt-tokens",
        "5",
        "--max-tokens",
        str(n),
        "--seed",
        "0",
        "--warmup",
        "1",
        "--repeats",
        "2",
    ]


@pytest.mark.parametrize("n", [1, 3])
def test_cpu_phases_and_no_phantom_decode(tiny_qwen3_8, monkeypatch, capsys, n):
    def forbidden(*args, **kwargs):
        pytest.fail("CPU 不得觸發 CUDA 同步")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    assert phase.main(_args(tiny_qwen3_8, n)) == 0
    raw = capsys.readouterr().out
    assert str(tiny_qwen3_8) not in raw
    report = json.loads(raw)
    assert [row["mode"] for row in report["rows"]] == ["greedy", "sample"]
    for row in report["rows"]:
        assert len(row["samples"]) == 2
        for sample in row["samples"]:
            assert sample["prefill_step_ms"] == pytest.approx(
                sample["schedule_ms"] + sample["scheduled_to_first_ms"]
            )
            assert len(sample["decode_steps_ms"]) == n - 1
        for key, steps in (("prefill", 1), ("decode", n - 1)):
            trace = row["replay"][key]
            if not steps:
                assert trace is None
                continue
            assert trace["steps"] == trace["sampler_calls"] == steps
            assert "mm_by_shape" not in trace
            assert trace["forward_cpu_us"] > 0 and trace["logits_cpu_us"] > 0
            assert trace["cuda_sync_cpu_us"] is None and trace["cuda_kernel_us"] is None
            ops = trace["top_aten_self_cpu_us"]
            assert 0 < len(ops) <= 5
            assert [op["us"] for op in ops] == sorted((op["us"] for op in ops), reverse=True)


def test_step_clock_excludes_setup_and_gaps(monkeypatch):
    seq = SimpleNamespace(
        output_ids=[],
        sampling=SamplingParams(max_tokens=2),
        error=None,
        num_preemptions=0,
        finished=False,
    )
    engine = SimpleNamespace(
        last_step_ran=True,
        last_batch=[seq],
        last_batch_scheduled_at=0.0,
        add_request=lambda *_: seq,
    )

    def step():
        seq.output_ids.append(1)
        seq.finished = len(seq.output_ids) == 2

    engine.step = step
    monkeypatch.setattr(phase, "monotonic", iter([0.0, 0.05, 0.09, 0.10]).__next__)
    monkeypatch.setattr(phase, "validate_run", lambda *_: [1, 1])
    _, sample = phase._measure(engine, [1], seq.sampling, "greedy", None, False)
    assert sample["schedule_ms"] == 0.0
    assert sample["scheduled_to_first_ms"] == 50
    assert sample["decode_steps_ms"] == pytest.approx([10])


def test_cuda_sync_only_inside_step(monkeypatch):
    cpu = torch.autograd.DeviceType.CPU
    gpu = torch.autograd.DeviceType.CUDA

    def event(name, us, parent=None, device=cpu):
        return SimpleNamespace(name=name, cpu_time_total=us, cpu_parent=parent, device_type=device)

    step = event("engine.step", 100)
    forward = event("engine.forward", 80, step)
    events = [
        forward,
        event("engine.logits", 10, step),
        event("cudaStreamSynchronize", 7, forward),
        event("cudaDeviceSynchronize", 3, step),
        event("cudaDeviceSynchronize", 900),
        event("cudaStreamSynchronize", 50, step, gpu),
    ]
    monkeypatch.setattr(phase, "_extract_profile_metrics", lambda *_: {"sampler_calls": 1})
    result = phase._phase_metrics(SimpleNamespace(events=lambda: events), "prefill", 1, True)
    assert result["cuda_sync_calls"] == 2
    assert result["cuda_sync_cpu_us"] == 10


def test_trace_error_releases_cache_and_restores_engine(tiny_qwen3_8, monkeypatch, capsys):
    args = _args(tiny_qwen3_8, 3)
    engine = phase.build_engine(phase.parse_args(args, "test"))
    original = engine.model.forward, engine.model.logits, engine.sampler
    monkeypatch.setattr(phase, "build_engine", lambda _: engine)

    def fail(*_):
        raise RuntimeError("missing trace")

    monkeypatch.setattr(phase, "_phase_metrics", fail)
    with pytest.raises(RuntimeError, match="missing trace"):
        phase.main(args)
    assert capsys.readouterr().out == ""
    assert (engine.model.forward, engine.model.logits, engine.sampler) == original
    assert not engine.has_unfinished()
    engine.cache.check_idle()


def test_replay_checks_output(tiny_qwen3_8, monkeypatch, capsys):
    measure = phase._measure

    def mismatch(*args):
        ids, sample = measure(*args)
        return [-1] * len(ids), sample

    monkeypatch.setattr(phase, "_measure", mismatch)
    args = _args(tiny_qwen3_8, 2)
    args[-1] = "1"
    with pytest.raises(RuntimeError, match="輸出 token IDs"):
        phase.main(args)
    assert capsys.readouterr().out == ""


def test_record_shapes_cpu(tiny_qwen3_8, capsys):
    assert phase.main([*_args(tiny_qwen3_8, 3), "--record-shapes"]) == 0
    report = json.loads(capsys.readouterr().out)
    for row in report["rows"]:
        for key, length in (("prefill", 5), ("decode", 1)):
            ops = row["replay"][key]["mm_by_shape"]
            assert ops and any(op["input_shapes"][0][0] == length for op in ops)
            assert all(op["calls"] > 0 and op["self_cuda_us"] is None for op in ops)
            assert len({str(op["input_shapes"]) for op in ops}) == len(ops)
            assert [op["self_cpu_us"] for op in ops] == sorted(
                (op["self_cpu_us"] for op in ops), reverse=True
            )


def _matrix_op(shapes, cpu, cuda):
    return SimpleNamespace(
        device_type=torch.autograd.DeviceType.CPU,
        key="aten::mm",
        input_shapes=shapes,
        self_cpu_time_total=cpu,
        self_device_time_total=cuda,
        count=4,
    )


def _matrix_trace(*events):
    def averages(*, group_by_input_shape):
        assert group_by_input_shape
        return events

    return SimpleNamespace(key_averages=averages)


def test_matrix_cuda_ranks_by_device_time_and_excludes_device_events():
    first = _matrix_op([[2, 3], [3, 5]], 5, 16)
    second = _matrix_op([[2, 3], [3, 8]], 60, 4)
    duplicate = _matrix_op(first.input_shapes, 0, 16)
    duplicate.device_type = torch.autograd.DeviceType.CUDA
    other = _matrix_op([], 200, 300)
    other.key = "aten::linear"
    rows = phase._matrix_metrics(_matrix_trace(second, duplicate, other, first), True)
    assert [row["self_cuda_us"] for row in rows] == [16, 4]
    assert rows[0] == {
        "input_shapes": first.input_shapes,
        "calls": 4,
        "self_cpu_us": 5,
        "self_cuda_us": 16,
    }


@pytest.mark.parametrize("shapes", [None, [], [[1, 3]], [[1], [1, 2]], [[1, 2], [3, 4]]])
def test_matrix_rejects_invalid_shapes(shapes):
    with pytest.raises(RuntimeError, match="二維"):
        phase._matrix_metrics(_matrix_trace(_matrix_op(shapes, 2, 1)), True)


def test_matrix_rejects_missing_measurements():
    with pytest.raises(RuntimeError, match="未收集"):
        phase._matrix_metrics(_matrix_trace(), False)
    with pytest.raises(RuntimeError, match="CUDA"):
        phase._matrix_metrics(_matrix_trace(_matrix_op([[1, 3], [3, 4]], 2, 0)), True)


@pytest.mark.parametrize("mode", ["sample", "greedy"])
def test_isolated_mode(tiny_qwen3_8, capsys, mode):
    phase.main([*_args(tiny_qwen3_8, 2), "--record-shapes", "--mode", mode])
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert [r["mode"] for r in rows] == [mode]
    assert rows[0]["replay"]["decode"]["mm_by_shape"]


def test_profiles_never_precede_timed_runs(tiny_qwen3_8, monkeypatch):
    calls = []
    measure, replay = phase._measure, phase._replay

    def record_measure(*args, **kwargs):
        calls.append("measure")
        return measure(*args, **kwargs)

    def record_replay(*args, **kwargs):
        calls.append("replay")
        return replay(*args, **kwargs)

    monkeypatch.setattr(phase, "_measure", record_measure)
    monkeypatch.setattr(phase, "_replay", record_replay)
    phase.main(_args(tiny_qwen3_8, 1))
    assert calls == ["measure"] * 4 + ["replay"] * 2
