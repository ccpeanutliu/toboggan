"""Dense inference split along output (column) or input (row) features.

Reference: torch 2.15.0 distributed/tensor/parallel/style.py,
ColwiseParallel and RowwiseParallel for Linear. PyTorch stores W[out, in].
This single-host reference starts from a full weight on every worker, makes
private shards, and restores a replicated output. No checkpoint distribution.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor


def _check_layout(rank: int, size: int):
    if (
        type(size) is not int
        or size not in (1, 2, 4)
        or type(rank) is not int
        or not 0 <= rank < size
    ):
        raise ValueError("expected valid rank and size 1, 2 or 4")


@dataclass(frozen=True)
class LinearShard:
    weight: Tensor
    bias: Tensor | None
    layout: str
    rank: int
    size: int

    @classmethod
    def from_full(cls, weight: Tensor, bias: Tensor | None, layout: str, rank: int, size: int):
        """Copy a parameter slice, including only this rank's share of bias."""
        _check_layout(rank, size)
        if layout not in ("column", "row"):
            raise ValueError("expected column or row layout")
        if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
            raise ValueError("expected a floating point matrix")
        if bias is not None and (
            bias.shape != weight.shape[:1]
            or bias.device != weight.device
            or bias.dtype != weight.dtype
        ):
            raise ValueError("invalid linear bias")
        dim = 0 if layout == "column" else 1
        if weight.size(dim) % size:
            raise ValueError("sharded dimension must be divisible by size")
        w = weight.chunk(size, dim)[rank].detach().clone(memory_format=torch.contiguous_format)
        if bias is not None:
            if dim == 0:
                bias = bias.chunk(size)[rank]
            bias = bias.detach().clone()
        return cls(w, bias, layout, rank, size)

    def partial(self, x: Tensor) -> Tensor:
        """Start from replicated input. Add replicated row bias only after reduction."""
        if self.layout == "column":
            return F.linear(x, self.weight, self.bias)
        if x.shape[-1] != self.size * self.weight.shape[1]:
            raise ValueError("invalid row-parallel input width")
        return F.linear(x.chunk(self.size, -1)[self.rank], self.weight)

    def distributed(self, x: Tensor) -> Tensor:
        """One invocation on every worker with the same input and sharding plan."""
        if not dist.is_initialized() or (dist.get_rank(), dist.get_world_size()) != (
            self.rank,
            self.size,
        ):
            raise ValueError("shard does not match active process group")
        part = self.partial(x).contiguous()
        if self.layout == "column":
            pieces = [torch.empty_like(part) for _ in range(self.size)]
            dist.all_gather(pieces, part)
            return torch.cat(pieces, -1)
        dist.all_reduce(part)
        return part if self.bias is None else part + self.bias


def simulate_linear(
    x: Tensor, weight: Tensor, bias: Tensor | None, layout: str, size: int
) -> Tensor:
    """Serial control using the same shard math as the worker implementation."""
    _check_layout(0, size)
    parts = [
        LinearShard.from_full(weight, bias, layout, rank, size).partial(x) for rank in range(size)
    ]
    if layout == "column":
        return torch.cat(parts, -1)
    out = torch.stack(parts).sum(0)
    return out if bias is None else out + bias
