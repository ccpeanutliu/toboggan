"""效能基準的固定 workload（計畫第 8 節）。

前兩組對應 vLLM Qwen4 day-0 文章的 "RL rollout (512 in / 2048 out, c=32 / c=64)" 與
"Uncached 8K in / 1K out (c=1 / c=32)"。文章沒有寫 benchmark 工具、request 數與資料集，
所以下面這些是本專案自己的定義，不保證和文章完全相同：

- 「8K」取 8,192、「1K」取 1,024、「100K」取 100,000。
- 輸入是隨機 token id（見 client.py），每個 request 都不同，所以不會命中 prefix cache。
- 每個並發數送 max(8, 4 × 並發數) 個 request；100K 那組固定 4 個。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    name: str
    input_tokens: int
    output_tokens: int
    concurrency: tuple[int, ...]
    requests: int | None = None  # None：max(8, 4 × 並發數)

    def num_requests(self, concurrency: int) -> int:
        return self.requests if self.requests is not None else max(8, 4 * concurrency)


PLAN_WORKLOADS: tuple[Workload, ...] = (
    Workload("rollout_512_2048", 512, 2048, (1, 32, 64)),
    Workload("uncached_8k_1k", 8192, 1024, (1, 32)),
    Workload("long_100k_1k", 100_000, 1024, (1,), requests=4),
)


def from_config(raw: list[dict] | None) -> tuple[Workload, ...]:
    """設定檔的 [[bench.workloads]] 可以覆蓋預設值（測試用的小 workload 也走這裡）。"""
    if not raw:
        return PLAN_WORKLOADS
    return tuple(
        Workload(
            name=w["name"],
            input_tokens=int(w["input_tokens"]),
            output_tokens=int(w["output_tokens"]),
            concurrency=tuple(int(c) for c in w["concurrency"]),
            requests=int(w["requests"]) if "requests" in w else None,
        )
        for w in raw
    )


def select(workloads: tuple[Workload, ...], names: list[str] | None) -> tuple[Workload, ...]:
    if not names:
        return workloads
    by_name = {w.name: w for w in workloads}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"沒有這些 workload：{unknown}，現有：{sorted(by_name)}")
    return tuple(by_name[n] for n in names)


# Synthetic shapes for paired endpoint comparisons, independent of the M0 defaults.
SUITES = {
    "plan": PLAN_WORKLOADS,
    "service": (
        Workload("chatbot", 512, 128, (1, 8)),
        Workload("rag", 8192, 256, (1, 8)),
        Workload("batch", 512, 2048, (32, 64)),
    ),
    "proxy": (
        Workload("chatbot", 128, 16, (2,), 4),
        Workload("rag", 640, 8, (1,), 2),
        Workload("batch", 64, 8, (8,), 8),
    ),
}
