"""Text router for DeepSeek-V4.1-Flash-1214 revision 8108c1f.

References: inference/model.py Gate.forward and ModelArgs, inference/config.json.
The backbone uses sqrtsoftplus, temperature 1, six of 384 routed experts,
normalized scores, and a multiplier of 1.5. The single shared expert is
unconditional and does not consume one of the six positions.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_PRECISIONS = (torch.float32, torch.bfloat16)


@dataclass(frozen=True)
class Routes:
    """Columns are slots of each token's top-k, not expert ids themselves."""

    indices: torch.Tensor
    weights: torch.Tensor

    def validate(self, x: torch.Tensor, count: int) -> None:
        ids, values = self.indices, self.weights
        if (
            ids.ndim != 2
            or ids.shape != values.shape
            or ids.shape[0] != len(x)
            or not 1 <= ids.shape[1] <= count
            or ids.dtype != torch.long
            or values.dtype != torch.float32
            or ids.device != x.device
            or values.device != x.device
        ):
            raise ValueError("invalid route shape, dtype or device")
        if (
            (ids < 0).any()
            or (ids >= count).any()
            or not torch.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("invalid expert id or routing weight")
        if (ids.sort(dim=-1).values.diff(dim=-1) == 0).any():
            raise ValueError("duplicate expert within a token")


def route(
    x: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int = 6,
    temperature: float = 1.0,
    route_scale: float = 1.5,
) -> Routes:
    """Score [tokens, hidden] against [experts, hidden] using FP32.

    Keep the reference's torch.topk semantics for ties. Equal cutoff scores
    have no guaranteed ordering across devices. No image or draft routing.
    """
    if (
        gate.ndim != 2
        or not gate.numel()
        or x.ndim != 2
        or x.shape[1] != gate.shape[1]
        or bias.shape != (gate.shape[0],)
        or bias.dtype != torch.float32
        or x.dtype not in _PRECISIONS
        or gate.dtype not in _PRECISIONS
        or gate.device != x.device
        or bias.device != x.device
    ):
        raise ValueError("invalid text gate shape, dtype or device")
    if type(top_k) is not int or not 1 <= top_k <= gate.shape[0]:
        raise ValueError("invalid top_k")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0
        for v in (temperature, route_scale)
    ):
        raise ValueError("expected finite positive temperature and route_scale")
    logits = F.linear(x.float(), gate.float()) / temperature
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite gate logits")
    raw = F.softplus(logits).sqrt()
    selection = raw + bias
    if not torch.isfinite(selection).all():
        raise ValueError("nonfinite adjusted scores")
    ids = selection.topk(top_k, dim=1).indices
    # Bias steers traffic, but cannot increase a selected expert's contribution.
    selected = raw.gather(1, ids)
    if top_k > 1:
        selected = selected / (selected.sum(dim=1, keepdim=True) + 1e-20)
    result = Routes(ids, selected * route_scale)
    result.validate(x, len(gate))
    return result
