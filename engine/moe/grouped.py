"""Padded per-expert batches for the 8108c1f text MoE reference.

Reference: inference/model.py MoE.forward and PyTorch 2.15 torch.bmm.
This experiment rearranges tokens, not the model's projection matrices.
Every active expert receives the busiest active expert's row capacity.
"""

import torch

from engine.moe.reference import ExpertBank, _activation, _expert, _validate
from engine.moe.router import Routes


def _assignments(
    rows: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, experts: ExpertBank, limit: float
) -> torch.Tensor:
    """One row per routed slot, in and out. Caller validates ids and devices."""
    if not rows.shape[0]:
        return torch.empty_like(rows)
    ordered, order = ids.sort(stable=True)
    active, groups, counts = ordered.unique_consecutive(return_inverse=True, return_counts=True)
    capacity = int(counts.max())
    starts = counts.cumsum(0) - counts
    offsets = torch.arange(len(rows), device=rows.device) - starts[groups]
    # Invert the sort while assigning each original request its padded slot.
    slots = torch.empty_like(order)
    slots[order] = groups * capacity + offsets
    size = len(active) * capacity
    padded = rows.new_zeros(size, rows.shape[1])
    padded[slots] = rows
    factors = weights.new_zeros(size)
    factors[slots] = weights
    batch = padded.view(len(active), capacity, -1)

    # Typical batches hit the entire bank. Avoid an additional weight copy.
    def project(values, matrix):
        bank = matrix if len(active) == len(experts) else matrix.index_select(0, active)
        return torch.bmm(values, bank.transpose(1, 2))

    gate = project(batch, experts.w1)
    up = project(batch, experts.w3)
    hidden = _activation(gate, up, limit, factors.view(len(active), capacity))
    return project(hidden, experts.w2).flatten(0, 1)[slots]


def _merge(x, routes, values, shared, limit):
    # Preserve reference addition order even when the router returned a
    # different slot order or a remote worker processed the token first.
    parts = values.reshape(*routes.indices.shape, x.shape[1])
    ordering = routes.indices.argsort(dim=1)
    aligned = parts.gather(1, ordering.unsqueeze(-1).expand_as(parts))
    total = torch.zeros_like(x, dtype=torch.float32)
    for term in aligned.unbind(1):
        total += term
    total += _expert(x, shared, 0, limit)
    return total.to(x.dtype)


def moe_grouped(
    x: torch.Tensor, routes: Routes, experts: ExpertBank, shared: ExpertBank, *, limit: float = 10.0
) -> torch.Tensor:
    """Padded grouped GEMM. Uses precomputed assignments and dense weights."""
    _validate(x, experts, shared, limit)
    routes.validate(x, len(experts))
    rows = x.repeat_interleave(routes.indices.shape[1], dim=0)
    values = _assignments(rows, routes.indices.flatten(), routes.weights.flatten(), experts, limit)
    return _merge(x, routes, values, shared, limit)
