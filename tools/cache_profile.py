"""單一 token decode 與混合 cache 容量的離線 CPU 診斷 CLI（Architecture Audit M3.5-E2e）。

執行方式：
    python -m tools.cache_profile [--contexts 16 128 512] [--block-size 16]
        [--warmup 2] [--repeats 7] [--slots 1 3 8] [--budget-bytes 1048576]

參考既有模組：`tools.cache_gather`、`tools.cache_timing`、`tools.cache_memory`、
`tools.cache_capacity`。

口徑與單位說明：
- `context` 代表包含最後一個待 decode token 在內的總序列長度（`context > 1` 時先寫入前
  `context - 1` 個 prefix token，再量測最後一個 token 的單步 decode）。
- 每個請求的 `context` 依序輸出連續（`fragmented=False`）與碎片化（`fragmented=True`）
  兩筆量測，並附上對應 `decode_case` 的 `pool` 記憶體統計。
- 耗時欄位（`view_median_ns`、`append_median_ns`、`gather_median_ns`）單位為奈秒
  （ns，中位數），三者不可直接相加；記憶體與容量欄位（`index_bytes`、`gather_bytes`、
  `pool.*`、`budget_bytes`、`gdn_bytes`、`block_bytes`、`deficit_bytes`）單位為
  整數位元組（bytes），`blocks`、`slots`、`kv_tokens` 為整數計數。

限制與排除項目：
- `gather_median_ns` 為額外唯讀重播（與 `append_kv` 內部 gather 重疊），非獨立核心速度。
- 不含 SDPA / attention 計算、PyTorch allocator 峰值開銷或 fragmentation。
- 僅在 CPU 上使用合成規格執行，不涉及 GPU、不載入真實模型、不寫入檔案、不變更全域執行緒。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence

import torch

from tools.cache_capacity import capacity_rows
from tools.cache_gather import _build_spec, decode_case
from tools.cache_memory import pool_bytes
from tools.cache_timing import measure_decode

_DEFAULT_CONTEXTS = [16, 128, 512]
_DEFAULT_BLOCK_SIZE = 16
_DEFAULT_WARMUP = 2
_DEFAULT_REPEATS = 7
_DEFAULT_SLOTS = [1, 3, 8]
_DEFAULT_BUDGET_BYTES = 1048576


def _bounded_int(
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> Callable[[str], int]:
    """建立 argparse 整數參數驗證器，拒絕非整數與越界值。"""

    def _parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} 必須為整數，收到 {raw!r}") from exc
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{name} 必須 >= {minimum}，收到 {value}")
        if maximum is not None and value > maximum:
            raise argparse.ArgumentTypeError(f"{name} 必須 <= {maximum}，收到 {value}")
        return value

    return _parse


def _build_parser() -> argparse.ArgumentParser:
    """建立離線 cache 診斷 CLI 的參數解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m tools.cache_profile",
        description="CPU 合成 paged KV / GDN cache 離線診斷工具。",
    )
    parser.add_argument(
        "--contexts",
        type=_bounded_int("context", 1, 65536),
        nargs="+",
        default=list(_DEFAULT_CONTEXTS),
        help="一或多個總序列長度（1..65536，預設 16 128 512）。",
    )
    parser.add_argument(
        "--block-size",
        type=_bounded_int("block_size", 1, 1024),
        default=_DEFAULT_BLOCK_SIZE,
        help="每個 KV block 的 token 數（1..1024，預設 16）。",
    )
    parser.add_argument(
        "--warmup",
        type=_bounded_int("warmup", 0, 1000),
        default=_DEFAULT_WARMUP,
        help="暖機迭代次數（0..1000，預設 2）。",
    )
    parser.add_argument(
        "--repeats",
        type=_bounded_int("repeats", 1, 1000),
        default=_DEFAULT_REPEATS,
        help="計時取樣次數（1..1000，預設 7）。",
    )
    parser.add_argument(
        "--slots",
        type=_bounded_int("slots", 1),
        nargs="+",
        default=list(_DEFAULT_SLOTS),
        help="欲試算容量的併發 slot 數清單（正整數，預設 1 3 8）。",
    )
    parser.add_argument(
        "--budget-bytes",
        type=_bounded_int("budget_bytes", 0),
        default=_DEFAULT_BUDGET_BYTES,
        help="可供 cache 池分配的淨位元組預算（>= 0，預設 1048576）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """執行離線 CPU 合成診斷，於 stdout 輸出單一 JSON 報告並回傳 0。"""
    args = _build_parser().parse_args(argv)

    capacity = capacity_rows(
        _build_spec(),
        args.budget_bytes,
        args.block_size,
        args.slots,
    )

    rows: list[dict[str, object]] = []
    for context in args.contexts:
        for fragmented in (False, True):
            timing = measure_decode(
                context,
                args.block_size,
                fragmented,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            with decode_case(context, args.block_size, fragmented) as (cm, _, _, _):
                pool = pool_bytes(cm)
            rows.append({**timing, "pool": pool})

    report: dict[str, object] = {
        "mode": "CPU synthetic",
        "device": "cpu",
        "synthetic": True,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "budget_bytes": args.budget_bytes,
        "capacity": capacity,
        "rows": rows,
    }
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
