"""單一 token decode 的 CPU KV cache 耗時量測工具。

僅在 CPU 上針對合成 paged KV cache 量測單一 token decode 的固定輸入耗時，不載入任何真實模型，
亦不更動全域執行緒或隨機種子設定。
參考既有模組：`tools.cache_gather`、`engine.cache.manager`。

三項獨立量測皆以 `time.perf_counter_ns` 記錄並取中位數（奈秒），不可直接相加：
- `view_median_ns`：`PagedCacheManager.view(batch)` 建構與索引計算耗時。
- `append_median_ns`：`PagedCacheView.append_kv`（含寫入與 gather）耗時。
- `gather_median_ns`：在寫入完成後，對攤平 K/V 與同一個 `view._index[0]` 以進階索引
  獨立重播純唯讀 gather 的耗時；此為重播讀取值，並非獨立核心速度。
"""

from __future__ import annotations

import statistics
import time

import torch

from tools.cache_gather import decode_case


def _validate_sample_counts(warmup: int, repeats: int) -> None:
    """驗證 warmup 與 repeats 皆為非布林整數且符合下界。"""
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup 必須是 >= 0 的整數，收到 {warmup!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats 必須是 >= 1 的整數，收到 {repeats!r}")


def _verify_kv(
    actual_k: torch.Tensor,
    actual_v: torch.Tensor,
    expected_k: torch.Tensor,
    expected_v: torch.Tensor,
    label: str,
) -> None:
    """逐項驗證輸出 K/V 的形狀、型別與內容是否完全符合預期。"""
    if actual_k.shape != expected_k.shape or actual_v.shape != expected_v.shape:
        raise RuntimeError(f"{label} 輸出形狀不符預期")
    if actual_k.dtype != expected_k.dtype or actual_v.dtype != expected_v.dtype:
        raise RuntimeError(f"{label} 輸出型別不符預期")
    if not (torch.equal(actual_k, expected_k) and torch.equal(actual_v, expected_v)):
        raise RuntimeError(f"{label} 輸出內容與預期不符")


def measure_decode(
    context: int,
    block_size: int,
    fragmented: bool,
    *,
    warmup: int = 2,
    repeats: int = 7,
) -> dict[str, int | float | bool]:
    """量測單一 token decode 的 view、append_kv 與獨立唯讀 gather 重播耗時。

    在 `decode_case` 建立的固定 CPU 情境上，依序執行 `warmup` 次暖機與 `repeats` 次取樣；
    每次迭代建立一個全新的 `cm.view(batch)`，執行一次 `append_kv` 後呼叫
    `view.forward_done([1])`，全程不推進 `seq.num_computed`。
    所有驗證皆在計時區段之外執行，若任一輸出與預期不符則拋出 `RuntimeError`。
    """
    _validate_sample_counts(warmup, repeats)

    view_samples: list[int] = []
    append_samples: list[int] = []
    gather_samples: list[int] = []
    index_bytes = 0
    gather_bytes = 0

    with decode_case(context, block_size, fragmented) as (cm, batch, k, v):
        kv_heads = cm.spec.kv_heads
        head_dim = cm.spec.head_dim
        expected_k = torch.arange(
            context * kv_heads * head_dim,
            dtype=cm.spec.kv_dtype,
        ).view(context, kv_heads, head_dim)
        expected_v = -expected_k

        kp = cm.k[0].view(-1, *cm.k[0].shape[2:])
        vp = cm.v[0].view(-1, *cm.v[0].shape[2:])

        for sample_idx in range(warmup + repeats):
            t0 = time.perf_counter_ns()
            view = cm.view(batch)
            view_ns = time.perf_counter_ns() - t0

            t0 = time.perf_counter_ns()
            appended_k, appended_v = view.append_kv(0, 0, k, v)
            append_ns = time.perf_counter_ns() - t0
            view.forward_done([1])

            idx = view._index[0]
            t0 = time.perf_counter_ns()
            gathered_k = kp[idx]
            gathered_v = vp[idx]
            gather_ns = time.perf_counter_ns() - t0

            _verify_kv(appended_k, appended_v, expected_k, expected_v, "append_kv")
            _verify_kv(gathered_k, gathered_v, expected_k, expected_v, "gather")

            if sample_idx >= warmup:
                view_samples.append(view_ns)
                append_samples.append(append_ns)
                gather_samples.append(gather_ns)
                index_bytes = idx.nbytes
                gather_bytes = gathered_k.nbytes + gathered_v.nbytes

    return {
        "context": context,
        "block_size": block_size,
        "fragmented": fragmented,
        "warmup": warmup,
        "repeats": repeats,
        "index_bytes": index_bytes,
        "gather_bytes": gather_bytes,
        "view_median_ns": statistics.median(view_samples),
        "append_median_ns": statistics.median(append_samples),
        "gather_median_ns": statistics.median(gather_samples),
    }
