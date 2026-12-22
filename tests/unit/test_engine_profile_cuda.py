"""以已安裝的 PyTorch 時間區間檢查 CUDA 事件彙整，CPU 環境也能跑。"""

from types import SimpleNamespace

import pytest
import torch
from torch.autograd.profiler_util import Interval

from tools.engine_profile import _extract_profile_metrics


def _event(name, duration, device=torch.autograd.DeviceType.CUDA, annotation=False):
    return SimpleNamespace(
        device_type=device,
        name=name,
        time_range=Interval(5, 5 + duration),
        is_user_annotation=annotation,
    )


def test_cuda_kernel_microseconds():
    events = [
        _event("host", 500, torch.autograd.DeviceType.CPU),
        _event("Memcpy DtoH", 100),
        _event("Memset", 80),
    ]
    # CUDA 重播會同時記錄主機的 record_function 與同名的裝置註記。
    averages = [
        SimpleNamespace(key="engine.sampler", device_type=device, count=4, cpu_time_total=us)
        for device, us in [(torch.autograd.DeviceType.CPU, 10), (torch.autograd.DeviceType.CUDA, 0)]
    ]
    prof = SimpleNamespace(events=lambda: events, key_averages=lambda: averages)
    with pytest.raises(RuntimeError, match="kernel"):
        _extract_profile_metrics(prof, "greedy", True)

    events.append(_event("engine.sampler", 50, annotation=True))
    events.extend([_event("a", 2), _event("b", 3), _event("a", 1.5)])
    metrics = _extract_profile_metrics(prof, "greedy", True)
    assert metrics["sampler_calls"] == 4
    assert metrics["sampler_cpu_us"] == 10
    assert metrics["cuda_events"] == 6
    assert metrics["cuda_kernel_us"] == 6.5
    assert metrics["cuda_top_kernels"] == [
        {"name": "a", "cuda_us": 3.5},
        {"name": "b", "cuda_us": 3.0},
    ]
