"""Capacity screens use exact integer byte counts and never imply a fit."""

import pytest

from tools.m7 import placement as p


def _report():
    return dict(
        model=p.ds.REPO,
        revision=p.ds.REVISION,
        inventory={"shards": 48, "full_checkpoint_payload_bytes": 1003},
        experts=384,
        weights_verified=False,
        inference_verified=False,
        text={"padding_agrees": False},
        local_shards={"missing": list(range(48))},
        estimate=dict(
            context=8192,
            batch=1,
            selected_weight_bytes=dict(
                experts_fp4=600, expert_scales=40, engram_fp8=240, engram_scales=10
            ),
            selected_weight_total=890,
            selected_state_total=48,
            selected_state_bytes={"compressed_bf16": 48},
        ),
    )


def test_pinned_inspection_and_ceilings(monkeypatch):
    calls = []

    def inspect(cfg, context, batch_size, verify_weights):
        calls.append((cfg, context, batch_size, verify_weights))
        return _report()

    monkeypatch.setattr(p.ds, "inspect_release", inspect)
    monkeypatch.setattr(p, "load_config", lambda f: {"config": f})
    result = p.run("local.toml", devices=(1, 2, 4, 8), device_bytes=320, reserve_bytes=30)
    assert calls == [({"config": "local.toml"}, 8192, 1, False)]
    assert not result["weights_verified"] and not result["inference_verified"]
    assert not result["padding_agrees"] and result["missing_shards"] == 48
    assert result["routed_experts_bytes"] == 640 and result["engram_bytes"] == 250
    assert result["remaining_payload_bytes"] == 113
    assert len(result["candidates"]) == 8
    single, host, *_ = result["candidates"]
    assert (
        single["largest_rank_lower_bound_bytes"] == 1051
        and single["remaining_upper_bound_bytes"] == -761
    )
    assert single["status"] == "excluded_by_lower_bound"
    assert (
        host["largest_rank_lower_bound_bytes"] == 801
        and host["host_payload_lower_bound_bytes"] == 250
    )
    four = result["candidates"][4]
    assert four["experts_per_layer_per_rank"] == 96
    assert four["largest_rank_lower_bound_bytes"] == 263
    assert four["replicated_cache_rank_lower_bound_bytes"] == 299
    assert (
        four["remaining_upper_bound_bytes"] == 27
        and four["replicated_cache_remaining_upper_bound_bytes"] == -9
    )
    assert four["status"] == "requires_measurement"
    for r in result["candidates"]:
        assert r["gpu_payload_total_bytes"] + r["host_payload_lower_bound_bytes"] == 1003


@pytest.mark.parametrize("counts", [(), (0,), (1, 1), (5,), (True,), (-4,), (2.0,)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        p._bounds(_report(), counts, 100, 0)


@pytest.mark.parametrize("total,reserve", [(0, 0), (100, -1), (100, 100), (100, False), (200.0, 0)])
def test_invalid_device_budget(total, reserve):
    with pytest.raises(ValueError):
        p._bounds(_report(), [1], total, reserve)


def test_unexpected_report_or_missing_weights():
    report = _report()
    report["revision"] = "main"
    with pytest.raises(ValueError, match="pinned"):
        p._bounds(report, [1], 100, 0)
    report = _report()
    report["inventory"]["full_checkpoint_payload_bytes"] = 889
    with pytest.raises(ValueError, match="checkpoint"):
        p._bounds(report, [1], 100, 0)
    report = _report()
    report["estimate"]["selected_state_total"] = 88
    with pytest.raises(ValueError, match="state"):
        p._bounds(report, [1], 100, 0)
