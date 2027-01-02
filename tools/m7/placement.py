"""Optimistic memory bounds for two explicit DeepSeek placement scenarios.

Use tools.deepseek_preflight.inspect_release to recheck the pinned metadata
and reuse its model-specific FP4, FP8 and state estimates. Each scenario
includes all 48 shards' tensor payload, never safetensors headers. No weights
are loaded. A non-negative remainder is not evidence of a usable deployment.
"""

import argparse
import json

from tools import deepseek_preflight as ds
from tools.common.config import load_config


def _ceil(n, k):
    return (n + k - 1) // k


def _bounds(report, devices, device_bytes, reserve_bytes):
    if (
        report["revision"] != ds.REVISION
        or report["model"] != ds.REPO
        or report["inventory"]["shards"] != 48
        or report["experts"] != 384
    ):
        raise ValueError("expected pinned 48-shard, 384-expert release")
    if not devices or any(type(n) is not int or n < 1 or report["experts"] % n for n in devices):
        raise ValueError("device counts must divide the expert count per layer")
    if len(set(devices)) != len(devices):
        raise ValueError("duplicate device count")
    if (
        type(device_bytes) is not int
        or type(reserve_bytes) is not int
        or not 0 <= reserve_bytes < device_bytes
    ):
        raise ValueError("expected 0 <= reserve bytes < bytes per device")

    estimate = report["estimate"]
    w = estimate["selected_weight_bytes"]
    payload = report["inventory"]["full_checkpoint_payload_bytes"]
    experts = w["experts_fp4"] + w["expert_scales"]
    table = w["engram_fp8"] + w["engram_scales"]
    cache = estimate["selected_state_total"]
    if experts + table != estimate["selected_weight_total"] or payload < experts + table:
        raise ValueError("inconsistent checkpoint size")
    if cache != sum(estimate["selected_state_bytes"].values()):
        raise ValueError("inconsistent state size")

    rows = []
    for n in devices:
        for mode, host in (("all_resident", 0), ("host_engram", table)):
            weights = payload - host
            # With perfect partitioning the largest rank must still account
            # for at least the mean. Also show the cost of copying the cache.
            lower = _ceil(weights + cache, n)
            replicated = _ceil(weights, n) + cache
            balance = device_bytes - reserve_bytes - lower
            rows.append(
                dict(
                    strategy=mode,
                    devices=n,
                    experts_per_layer_per_rank=report["experts"] // n,
                    host_payload_lower_bound_bytes=host,
                    gpu_payload_total_bytes=weights,
                    largest_rank_lower_bound_bytes=lower,
                    remaining_upper_bound_bytes=balance,
                    replicated_cache_rank_lower_bound_bytes=replicated,
                    replicated_cache_remaining_upper_bound_bytes=device_bytes
                    - reserve_bytes
                    - replicated,
                    status="excluded_by_lower_bound" if balance < 0 else "requires_measurement",
                )
            )
    return dict(
        model=report["model"],
        revision=report["revision"],
        shards=report["inventory"]["shards"],
        missing_shards=len(report["local_shards"]["missing"]),
        weights_verified=report["weights_verified"],
        inference_verified=report["inference_verified"],
        padding_agrees=report["text"]["padding_agrees"],
        context=estimate["context"],
        batch_size=estimate["batch"],
        device_bytes=device_bytes,
        reserve_per_device_bytes=reserve_bytes,
        tensor_payload_bytes=payload,
        routed_experts_bytes=experts,
        engram_bytes=table,
        remaining_payload_bytes=payload - experts - table,
        selected_cache_bytes=cache,
        cache_breakdown=estimate["selected_state_bytes"],
        candidates=rows,
        limits=[
            "Logical bytes, including scales. All tensor groups in the index are included once.",
            "Assumes equally divisible experts, perfect weight balance and no repacking.",
            "Compare ideally split cache with a full cache copy per rank. Only selected cache buffers are counted.",
            "Host figure counts one Engram copy. RAM availability, staging buffers, transfers, communication and topology are unverified.",
            "No runtime workspace, fragmentation or loading peaks included. No speed or hardware support claim.",
        ],
    )


def run(
    config,
    *,
    context=8192,
    batch_size=1,
    devices=(1, 2, 4, 8),
    device_bytes=80_000_000_000,
    reserve_bytes=0,
):
    if type(context) is not int or type(batch_size) is not int:
        raise ValueError("context and batch size must be integers")
    report = ds.inspect_release(load_config(config), context, batch_size, verify_weights=False)
    return _bounds(report, devices, device_bytes, reserve_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m5.deepseek.toml")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--devices", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument(
        "--device-bytes", type=int, default=80_000_000_000, help="per GPU, default is 80 decimal GB"
    )
    parser.add_argument("--reserve-bytes", type=int, default=0, help="optional reserve on each GPU")
    args = parser.parse_args()
    try:
        report = run(**vars(args))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
