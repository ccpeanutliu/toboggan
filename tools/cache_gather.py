"""單一 token decode 的合成 CPU 或 CUDA 診斷 fixture。

僅用於重現 paged KV cache 在單一 token decode 時的讀寫與碎片化配置，不載入任何真實模型。
參考既有模組：`engine.cache.spec`、`engine.cache.manager`、`engine.core.sequence`。

合成規格：
- KV cache：僅第 0 層，2 個 KV head、head_dim=4、`torch.float32`。
- GDN state：第 1 層保留給合成 GDN state，conv=(2, 3) `bfloat16`、
  recurrent=(2, 2) `float32`（每條 sequence 28 bytes），共 3 個 slot。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.spec import CacheSpec, StateShape
from engine.core.sequence import Batch, Sequence

_MAX_CONTEXT = 65536
_MAX_BLOCK_SIZE = 1024
_KV_HEADS = 2
_HEAD_DIM = 4
_NUM_SLOTS = 3


def _build_spec() -> CacheSpec:
    """建立合成診斷用的 CacheSpec（第 0 層 KV、第 1 層保留為 GDN state）。"""
    return CacheSpec(
        kv_layers=[0],
        kv_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        kv_dtype=torch.float32,
        state_shapes=[
            StateShape(
                layer=1,
                conv=(2, 3),
                conv_dtype=torch.bfloat16,
                recurrent=(2, 2),
                recurrent_dtype=torch.float32,
            )
        ],
    )


def _validate_args(context: int, block_size: int, fragmented: bool) -> None:
    """在配置記憶體前驗證參數型別與上下界。"""
    if isinstance(context, bool) or not isinstance(context, int):
        raise ValueError(f"context 必須是 int，收到 {type(context).__name__}")
    if not 1 <= context <= _MAX_CONTEXT:
        raise ValueError(f"context 必須在 1..{_MAX_CONTEXT}，收到 {context}")
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise ValueError(f"block_size 必須是 int，收到 {type(block_size).__name__}")
    if not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise ValueError(f"block_size 必須在 1..{_MAX_BLOCK_SIZE}，收到 {block_size}")
    if not isinstance(fragmented, bool):
        raise ValueError(f"fragmented 必須是 bool，收到 {type(fragmented).__name__}")


@contextmanager
def decode_case(
    context: int,
    block_size: int,
    fragmented: bool,
    *,
    device: str = "cpu",
) -> Iterator[tuple[PagedCacheManager, Batch, torch.Tensor, torch.Tensor]]:
    """建立單一 token decode 的合成情境（預設 CPU），結束時保證釋放並檢查 pool。

    參數 `context` 包含最後一個待 decode 的 token：
    - 若 `context > 1`，先透過 `PagedCacheView.append_kv` 與 `forward_done` 寫入前
      `context - 1` 個 prefix token，再配置最後一個 token 所需 block。
    - 完整 keys 為 `torch.arange(context * 8, dtype=torch.float32).view(context, 2, 4)`，
      values 為 `-keys`；yield 出的 `(k, v)` 為最後一個 token，形狀 `[1, 2, 4]`。
    - 若 `fragmented=True`，僅重排此 fixture 初始 free block 清單（先偶數再奇數，
      維持完整排列），確保實體 block ID 含尾端在內皆有間隔。
    """
    _validate_args(context, block_size, fragmented)

    if device not in ("cpu", "cuda"):
        raise ValueError("device 必須是 cpu 或 cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求 CUDA，但此環境沒有可用的 CUDA 裝置")

    needed_blocks = -(-context // block_size)
    num_blocks = needed_blocks * 2 if fragmented else needed_blocks
    cm = PagedCacheManager(
        spec=_build_spec(),
        num_blocks=num_blocks,
        block_size=block_size,
        num_slots=_NUM_SLOTS,
        device=device,
    )
    if fragmented:
        # pop() 從尾端取出，反轉後依序配出所有偶數 ID 再配奇數 ID，維持 0..num_blocks-1 排列
        order = list(range(0, num_blocks, 2)) + list(range(1, num_blocks, 2))
        cm._free_blocks = list(reversed(order))

    all_k = torch.arange(context * _KV_HEADS * _HEAD_DIM, dtype=torch.float32, device=device).view(
        context, _KV_HEADS, _HEAD_DIM
    )
    all_v = -all_k

    seq = Sequence(prompt_ids=[0] * max(1, context - 1))
    try:
        if context > 1:
            cm.allocate(seq, context - 1)
            prefill_batch = Batch.from_seqs([seq], is_prefill=True, device=device)
            prefill_view = cm.view(prefill_batch)
            prefill_view.append_kv(0, 0, all_k[:-1], all_v[:-1])
            prefill_view.forward_done([context - 1])
            seq.num_computed = context - 1
            seq.output_ids.append(0)

        cm.allocate(seq, 1)
        batch = Batch.from_seqs([seq], is_prefill=False, device=device)
        yield cm, batch, all_k[-1:], all_v[-1:]
    finally:
        cm.free(seq)
        cm.check_idle()
