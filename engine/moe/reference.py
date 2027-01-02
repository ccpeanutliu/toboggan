"""Dense, text-only MoE oracle.

Reference: DeepSeek-V4.1-Flash-1214 8108c1f inference/model.py Expert
and MoE. Weights here are already decoded. This isolates routing, the
asymmetric SwiGLU limits and accumulation from quantization error.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.moe.router import Routes


@dataclass(frozen=True)
class ExpertBank:
    """Each leading slice is one expert. A shared bank has one slice."""

    w1: torch.Tensor  # [experts, intermediate, hidden], gate
    w2: torch.Tensor  # [experts, hidden, intermediate], output
    w3: torch.Tensor  # [experts, intermediate, hidden], up

    def __len__(self):
        return len(self.w1)

    def validate(self, x: torch.Tensor) -> None:
        if (
            x.ndim != 2
            or x.dtype not in (torch.float32, torch.bfloat16)
            or self.w1.ndim != 3
            or not self.w1.numel()
            or x.shape[-1] != self.w1.shape[-1]
            or self.w3.shape != self.w1.shape
            or self.w2.shape != self.w1.transpose(-1, -2).shape
            or any(w.dtype != x.dtype or w.device != x.device for w in (self.w1, self.w2, self.w3))
        ):
            raise ValueError("invalid expert matrix layout, dtype or device")


def _validate(x, experts, shared, limit):
    experts.validate(x)
    shared.validate(x)
    if len(shared) != 1:
        raise ValueError("expected exactly one shared expert")
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("expected finite positive SwiGLU limit")


def _activation(gate, up, limit, weights):
    # Clamp before SiLU. In particular, the gate has no lower clipping bound.
    products = F.silu(gate.float().clamp_max(limit)) * up.float().clamp(-limit, limit)
    if weights is not None:
        products = products * weights.unsqueeze(-1)
    return products.to(gate.dtype)


def _expert(x, bank, expert, limit, weights=None):
    gate = F.linear(x, bank.w1[expert])
    up = F.linear(x, bank.w3[expert])
    return F.linear(_activation(gate, up, limit, weights), bank.w2[expert])


def moe_reference(
    x: torch.Tensor, routes: Routes, experts: ExpertBank, shared: ExpertBank, *, limit: float = 10.0
) -> torch.Tensor:
    """Run each assignment individually. Preserve ascending expert reduction order."""
    _validate(x, experts, shared, limit)
    routes.validate(x, len(experts))
    ranks = routes.indices.argsort(dim=1)
    expert_ids = routes.indices.gather(1, ranks).tolist()
    weights = routes.weights.gather(1, ranks)
    output = torch.zeros_like(x, dtype=torch.float32)
    for token, ids in enumerate(expert_ids):
        row = x[token : token + 1]
        for slot, expert in enumerate(ids):
            output[token] += _expert(row, experts, expert, limit, weights[token, slot])[0]
    output += _expert(x, shared, 0, limit)
    return output.to(x.dtype)
