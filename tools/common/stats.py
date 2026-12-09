"""Tensor 統計。報告要小到能帶出隔離環境，所以只帶統計值，不帶 tensor 本身。"""

from __future__ import annotations

import torch


def tensor_stats(t: torch.Tensor) -> dict:
    """mean、std、max abs 與 NaN / Inf 數。統計只算有限值，NaN 與 Inf 另外計數。"""
    x = t.detach().to(device="cpu", dtype=torch.float32)
    nan = int(torch.isnan(x).sum())
    inf = int(torch.isinf(x).sum())
    if nan or inf:
        x = x[torch.isfinite(x)]
    out = {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "nan": nan,
        "inf": inf,
    }
    if x.numel() == 0:
        return out | {"mean": None, "std": None, "max_abs": None}
    x64 = x.double()
    return out | {
        "mean": float(x64.mean()),
        "std": float(x64.std()) if x64.numel() > 1 else 0.0,
        "max_abs": float(x64.abs().max()),
    }
