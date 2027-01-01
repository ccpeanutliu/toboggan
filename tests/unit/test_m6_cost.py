"""M6-B checkpoint accounting, break-even and offline microbenchmark."""

import json

import pytest
import torch

from tools.m6.cost import INTERVALS, MIB, break_even_hits, capacity, main, release_specs


@pytest.mark.parametrize(
    "name,kv,full_state,gpu_paths,host_paths",
    [
        ("muse", 104, 78, [0, 0, 1, 2], [1, 3, 6, 9]),
        ("qwen", 512, 146.8125, [0, 0, 0, 0], [0, 1, 2, 2]),
    ],
)
def test_release_capacity_shares_global_pages_within_each_path(
    name, kv, full_state, gpu_paths, host_paths
):
    spec = release_specs()[name]
    assert spec.state_bytes_per_seq == full_state * MIB
    assert INTERVALS == (256, 512, 1024, 2048)
    for step, gpu, host in zip(INTERVALS, gpu_paths, host_paths, strict=True):
        row = capacity(spec, 8192, step, 1024 * MIB, 4096 * MIB)
        assert row["checkpoints"] == 8192 // step
        assert row["global_kv_bytes"] == kv * MIB
        state = full_state * MIB * row["checkpoints"]
        assert row["state_bytes"] == state
        assert row["placement"]["gpu"] == {
            "gpu_bytes": kv * MIB + state,
            "cpu_bytes": 0,
            "independent_paths": gpu,
        }
        assert row["placement"]["cpu"] == {
            "gpu_bytes": kv * MIB,
            "cpu_bytes": state,
            "independent_paths": host,
        }


@pytest.mark.parametrize("name", ["muse", "qwen"])
def test_short_prefix_and_alignment(name):
    spec = release_specs()[name]
    for prefix in (0, 128, 255):
        row = capacity(spec, prefix, 256, MIB, MIB)
        assert row["checkpoints"] == row["state_bytes"] == row["global_kv_bytes"] == 0
        assert row["reusable_tokens"] == 0 and row["tail_tokens"] == prefix
        assert all(place["independent_paths"] == 0 for place in row["placement"].values())
    row = capacity(spec, 2047, 512, 0, 0)
    assert row["reusable_tokens"] == 1536 and row["tail_tokens"] == 511
    assert row["global_kv_bytes"] == 1536 * spec.kv_bytes_per_token
    assert all(place["independent_paths"] == 0 for place in row["placement"].values())


def test_muse_only_valid_rows_saturate_at_one_ring_per_checkpoint():
    spec = release_specs()["muse"]
    row = capacity(spec, 3073, 1024, 256 * MIB, 200 * MIB)
    assert row["valid_rows_bytes"] == (39 + 78 + 78) * MIB
    assert row["state_bytes"] == 234 * MIB
    assert row["valid_rows_placement"]["cpu"]["independent_paths"] == 1
    assert row["placement"]["cpu"]["independent_paths"] == 0
    assert "valid_rows_bytes" not in capacity(release_specs()["qwen"], 3073, 1024, MIB, MIB)


def test_break_even_counts_additional_hits_and_never_claims_loss_as_a_win():
    assert break_even_hits(6, 2, 5) == 2
    assert break_even_hits(6.01, 2, 5) == 3
    assert break_even_hits(0, 2, 5) == 1
    assert break_even_hits(1, 2, 2) is None
    assert break_even_hits(1, 2, 1) is None
    for bad in (-1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            break_even_hits(1, bad, 2)


@pytest.mark.parametrize("args", [["--repeats", "0"], ["--warmup", "-1"], ["--gpu-mib", "-1"]])
def test_cli_invalid_bounds(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_real_tiny_cpu_forward_and_state_round_trip(tmp_path):
    output = tmp_path / "subdir" / "cost.json"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        main(["--output", str(output), "--warmup", "0", "--repeats", "1"])
    finally:
        torch.set_num_threads(threads)
    report = json.loads(output.read_text())
    assert report["environment"]["device"] == "cpu"
    assert report["environment"]["gpu"] is None
    for name, size in (("muse", 786432), ("qwen", 29952)):
        result = report["tiny_timings"][name]
        assert result["full_state_bytes"] == size
        assert [row["prefix_tokens"] for row in result["prefill"]] == [128, *INTERVALS]
        (copy,) = result["copies"]
        assert copy["verified"] is True and copy["storage"] == "cpu"
        assert {(row["prefix_tokens"], row["interval"]) for row in copy["break_even"]} == {
            (length, i) for length in INTERVALS for i in INTERVALS if i <= length
        }
        for measured in (copy["save"], copy["restore"], *(r["reread"] for r in result["prefill"])):
            assert measured["median_ms"] > 0
            assert measured["samples_ms"] == [measured["median_ms"]]
