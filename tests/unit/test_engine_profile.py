import json
import math

import pytest
import torch

from engine.core.sampler import Sampler
from tools.engine_profile import main


def test_real_engine_separate_replay(tiny_qwen3_8, monkeypatch, capsys):
    calls = []
    original = Sampler.sample_one

    def observe(self, logits, seq):
        calls.append((seq.sampling.greedy, seq.sampling.seed))
        return original(self, logits, seq)

    def forbidden(*args, **kwargs):
        pytest.fail("CPU request used CUDA synchronization")

    monkeypatch.setattr(Sampler, "sample_one", observe)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    rng = torch.get_rng_state()
    rc = main(
        [
            "--model-dir",
            str(tiny_qwen3_8),
            "--prompt-tokens",
            "5",
            "--max-tokens",
            "3",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "23",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert torch.equal(torch.get_rng_state(), rng)
    assert data["device"] == "cpu" and data["dtype"] == "fp32"
    assert data["prompt_tokens"] == 5 and data["max_tokens"] == 3
    assert str(tiny_qwen3_8) not in json.dumps(data)
    assert len(calls) == 24
    assert sum(greedy for greedy, _ in calls) == 12
    assert all(seed == 23 for greedy, seed in calls if not greedy)
    assert [r["mode"] for r in data["rows"]] == ["greedy", "sample"]
    for r in data["rows"]:
        assert r["generated_tokens"] == 3 and r["repeats"] == 2
        assert math.isfinite(r["request_median_ns"]) and r["request_median_ns"] > 0
        assert r["sampler_calls"] == 3 and r["sampler_cpu_us"] > 0
        assert r["sdpa_calls"] >= 3 and r["sdpa_cpu_us"] > 0
        assert r["cuda_events"] is None and r["cuda_kernel_us"] is None


def test_generation_error_never_yields_report(tiny_qwen3_8, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("sampler failed")

    monkeypatch.setattr(Sampler, "sample_one", fail)
    with pytest.raises(RuntimeError):
        main(
            [
                "--model-dir",
                str(tiny_qwen3_8),
                "--max-tokens",
                "2",
                "--warmup",
                "0",
                "--repeats",
                "1",
            ]
        )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "args",
    [
        ["--warmup", "-1"],
        ["--repeats", "0"],
        ["--max-tokens", "0"],
        ["--prompt-tokens", "0"],
        ["--device", "mps"],
        ["--device", "cuda"],
    ],
)
def test_reject_invalid_before_loading(args, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        main(["--model-dir", str(tmp_path), *args])
    assert e.value.code != 0 and not capsys.readouterr().out
