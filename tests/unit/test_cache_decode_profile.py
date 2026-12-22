import json
import math

import pytest
import torch

from tools.cache_decode_profile import main, measure_step
from tools.cache_gather import decode_case


@pytest.mark.parametrize("context", [1, 4, 9])
@pytest.mark.parametrize("fragmented", [False, True])
def test_cpu_decode_step(context, fragmented, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CPU path used CUDA synchronization")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    before = torch.get_rng_state()
    row = measure_step(context, 4, fragmented, device="cpu", warmup=1, repeats=2)
    assert torch.equal(before, torch.get_rng_state())
    assert row["context"] == context and row["fragmented"] is fragmented
    assert row["block_size"] == 4 and row["device"] == "cpu"
    assert row["repeats"] == 2 and row["warmup"] == 1
    assert row["cuda_wait_median_ns"] is None
    assert row["max_abs_error"] <= 1e-4
    for key in ("step_median_ns", "sdpa_median_ns", "cache_median_ns"):
        assert math.isfinite(row[key]) and row[key] >= 0
    with decode_case(context, 4, fragmented, device="cpu") as (cm, batch, k, v):
        assert (
            cm.device.type == k.device.type == v.device.type == batch.input_ids.device.type == "cpu"
        )


def test_reference_called_and_invalid_results_rejected(monkeypatch):
    calls = []

    def corrupt(q, k, v, *args, **kwargs):
        calls.append((tuple(q.shape), tuple(k.shape)))
        return torch.full_like(q, float("nan"))

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", corrupt)
    with pytest.raises(RuntimeError):
        measure_step(9, 4, True, device="cpu", warmup=0, repeats=1)
    assert calls and calls[0][0][-2] == 1 and calls[0][1][-2] == 9


def test_cli_schema_and_order(capsys):
    assert (
        main(
            [
                "--contexts",
                "1",
                "9",
                "--block-size",
                "4",
                "--device",
                "cpu",
                "--repeats",
                "1",
                "--warmup",
                "0",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["synthetic"] is True and data["device"] == "cpu"
    assert [(r["context"], r["fragmented"]) for r in data["rows"]] == [
        (1, False),
        (1, True),
        (9, False),
        (9, True),
    ]


def test_no_implicit_cpu_fallback(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        main(["--device", "cuda", "--contexts", "4"])
    assert e.value.code != 0 and not capsys.readouterr().out


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--contexts", "0"),
        ("--block-size", "0"),
        ("--repeats", "0"),
        ("--warmup", "-1"),
        ("--device", "mps"),
    ],
)
def test_reject_invalid(flag, value, capsys):
    with pytest.raises(SystemExit) as e:
        main([flag, value])
    assert e.value.code != 0 and not capsys.readouterr().out
