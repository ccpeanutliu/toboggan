"""量測 live PagedCacheManager 的 pool 記憶體用量（位元組）。

參考模組：`engine/cache/manager.py`（`PagedCacheManager`）與
`engine/cache/spec.py`（`CacheSpec`、`StateShape`）。

單位與口徑說明：
- 所有回傳值皆為整數位元組（`int`，bytes），直接加總實際 tensor 的 `nbytes`。
- 區分三類數值：
  1. 預留空間（reserved）：`kv_bytes`、`conv_bytes`、`recurrent_bytes`、
     `gdn_bytes`（`conv_bytes + recurrent_bytes`）與 `total_bytes`。
  2. 已指派空間（assigned）：依已配出的整塊 KV block（`assigned_kv_bytes`）
     與已配出的 GDN state slot（`assigned_gdn_bytes`）按比例計入。
  3. 閒置 GDN 空間（idle）：`idle_gdn_bytes = gdn_bytes - assigned_gdn_bytes`。

假設與排除項目：
- 假設每個 attention 層的 `k`、`v` 第一維皆為 `cm.num_blocks`，每個 GDN 層的
  `conv`、`recurrent` 第一維皆為 `cm.num_slots`（如 `PagedCacheManager` 所建）。
- `assigned_kv_bytes` 以整塊 block 計算，包含已配出 block 尾端尚未寫入的空位。
- 不含 PyTorch/CUDA allocator 額外開銷、fragmentation、`StateHandle` snapshot
  複本或 forward 期間的暫存 buffer。
- 唯讀檢查，不修改 cache 狀態，不觸發裝置同步、配置、tensor 複製或模型載入。
"""

from __future__ import annotations

from engine.cache.manager import PagedCacheManager


def pool_bytes(cm: PagedCacheManager) -> dict[str, int]:
    """回傳 live `PagedCacheManager` 各 pool 的記憶體位元組統計。

    支援僅有 KV 層（無 GDN state）或僅有 GDN 層（無 attention KV）的配置。
    """
    kv_bytes = sum(t.nbytes for t in cm.k.values()) + sum(t.nbytes for t in cm.v.values())
    conv_bytes = sum(t.nbytes for t in cm.conv.values())
    recurrent_bytes = sum(t.nbytes for t in cm.recurrent.values())
    gdn_bytes = conv_bytes + recurrent_bytes
    total_bytes = kv_bytes + gdn_bytes

    assigned_blocks = cm.num_blocks - cm.num_free_blocks
    assigned_slots = cm.num_slots - cm.num_free_slots
    assigned_kv_bytes = (kv_bytes // cm.num_blocks) * assigned_blocks
    assigned_gdn_bytes = (gdn_bytes // cm.num_slots) * assigned_slots
    idle_gdn_bytes = gdn_bytes - assigned_gdn_bytes

    return {
        "kv_bytes": kv_bytes,
        "conv_bytes": conv_bytes,
        "recurrent_bytes": recurrent_bytes,
        "gdn_bytes": gdn_bytes,
        "total_bytes": total_bytes,
        "assigned_kv_bytes": assigned_kv_bytes,
        "assigned_gdn_bytes": assigned_gdn_bytes,
        "idle_gdn_bytes": idle_gdn_bytes,
    }
