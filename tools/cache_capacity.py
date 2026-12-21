"""混合 KV / GDN cache 容量試算工具（Architecture Audit M3.5-E2b）。

參照 `engine/cache/spec.py` 的 `CacheSpec` 屬性（`kv_bytes_per_token`、
`state_bytes_per_seq`）與 `engine/server/__main__.py` 的 CUDA KV block
估算邏輯，以純整數運算估算不同併發 slot 數下可用的 KV block 數量。

本工具的 `budget_bytes` 代表已扣除模型權重與 `CUDA_RESERVE_BYTES` 之後、
可供 cache 池分配的淨預算（不同於整張 GPU 記憶體或 CPU 固定 `CPU_KV_BYTES`）。
不會實際配置大型緩衝區，也不變更任何 production sizing 邏輯。
"""

from __future__ import annotations

from collections.abc import Sequence

from engine.cache.spec import CacheSpec


def _require_int(value: object, name: str) -> int:
    """確認數值為 int（排除 bool 與其他非整數型別）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必須為整數，收到 {type(value).__name__}")
    return value


def _validate_spec(spec: CacheSpec) -> tuple[int, int]:
    """驗證 CacheSpec 是否受支援，回傳 (kv_bytes_per_token, state_bytes_per_seq)。"""
    if not isinstance(spec, CacheSpec):
        raise ValueError(f"spec 必須為 CacheSpec，收到 {type(spec).__name__}")
    kv_bytes_per_token = spec.kv_bytes_per_token
    if not spec.kv_layers or kv_bytes_per_token <= 0:
        raise ValueError("不支援沒有 KV cache 的純 state 模型規格")
    if spec.aux_bytes_per_block != 0:
        raise ValueError("不支援含 aux_bytes_per_block 的 CacheSpec")
    if spec.host_tables:
        raise ValueError("不支援含 host_tables 的 CacheSpec")
    state_bytes_per_seq = spec.state_bytes_per_seq
    if state_bytes_per_seq < 0:
        raise ValueError("state_bytes_per_seq 不可為負數")
    return kv_bytes_per_token, state_bytes_per_seq


def capacity_rows(
    spec: CacheSpec,
    budget_bytes: int,
    block_size: int,
    slot_counts: list[int],
) -> list[dict[str, int | bool]]:
    """依給定 cache 淨預算與各 slot 數，計算 KV block 容量與不足位元組數。

    參數：
        spec: 模型宣告的 `CacheSpec`（需含 KV cache，且不含 aux/host tables）。
        budget_bytes: 已扣除權重與 CUDA reserve 後的可用位元組預算（>= 0）。
        block_size: 每個 KV block 的 token 數（> 0）。
        slot_counts: 欲試算的併發 slot 數清單（非空，每個元素皆為正整數）。

    回傳：
        保留輸入順序與重複項的 dict 清單，每筆包含 `slots`、`gdn_bytes`、
        `block_bytes`、`blocks`、`kv_tokens`、`fits`、`deficit_bytes`。
    """
    kv_bytes_per_token, state_bytes_per_seq = _validate_spec(spec)
    budget = _require_int(budget_bytes, "budget_bytes")
    if budget < 0:
        raise ValueError("budget_bytes 不可為負數")
    blk_size = _require_int(block_size, "block_size")
    if blk_size <= 0:
        raise ValueError("block_size 必須為正整數")
    if isinstance(slot_counts, str | bytes) or not isinstance(slot_counts, Sequence):
        raise ValueError("slot_counts 必須為非空整數序列")
    if not slot_counts:
        raise ValueError("slot_counts 不可為空")

    validated_slots: list[int] = []
    for raw_slots in slot_counts:
        slots = _require_int(raw_slots, "slot_counts 元素")
        if slots <= 0:
            raise ValueError("slot_counts 元素必須為正整數")
        validated_slots.append(slots)

    block_bytes = blk_size * kv_bytes_per_token
    rows: list[dict[str, int | bool]] = []
    for slots in validated_slots:
        gdn_bytes = slots * state_bytes_per_seq
        remaining = budget - gdn_bytes
        blocks = max(0, remaining // block_bytes)
        kv_tokens = blocks * blk_size
        fits = blocks >= 1
        deficit_bytes = max(0, gdn_bytes + block_bytes - budget)
        rows.append(
            {
                "slots": slots,
                "gdn_bytes": gdn_bytes,
                "block_bytes": block_bytes,
                "blocks": blocks,
                "kv_tokens": kv_tokens,
                "fits": fits,
                "deficit_bytes": deficit_bytes,
            }
        )
    return rows
