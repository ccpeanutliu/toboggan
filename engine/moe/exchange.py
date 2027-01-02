"""Dispatch independent, rank-local token rows to equal contiguous expert shards.

Reference: 8108c1f inference/model.py MoE owns the same expert range per
rank, but uses replicated tokens and an all-reduce. This M7 experiment
instead exchanges routed rows with PyTorch 2.15 distributed_c10d.all_to_all_single.
Only the token origin runs the shared expert and merges the returned rows.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from engine.moe.grouped import _assignments, _merge
from engine.moe.reference import ExpertBank, _validate
from engine.moe.router import Routes


@dataclass(frozen=True)
class Exchange:
    hidden: torch.Tensor
    sent: tuple[int, ...]
    received: tuple[int, ...]


def _transfer(values, send, receive):
    output = values.new_empty((sum(receive), *values.shape[1:]))
    dist.all_to_all_single(
        output, values.contiguous(), output_split_sizes=receive, input_split_sizes=send
    )
    return output


@torch.no_grad()
def expert_parallel(
    x: torch.Tensor, routes: Routes, local: ExpertBank, shared: ExpertBank, *, limit: float = 10.0
) -> Exchange:
    """All ranks must participate, including those with no tokens or no assigned work.

    Caller supplies one local shard per rank in expert-id order and identical
    shared weights on all ranks. No activation gradients or quantized transport.
    """
    if not dist.is_initialized():
        raise RuntimeError("expert parallelism requires an initialized process group")
    world = dist.get_world_size()
    _validate(x, local, shared, limit)
    routes.validate(x, len(local) * world)
    # Catch accidental disagreement before exchanging variable-length payloads.
    signature = torch.tensor(
        [
            len(local),
            x.shape[1],
            local.w1.shape[1],
            shared.w1.shape[1],
            int(x.dtype == torch.bfloat16),
            routes.indices.shape[1],
            limit,
        ],
        dtype=torch.float64,
        device=x.device,
    )
    signatures = [torch.empty_like(signature) for _ in range(world)]
    dist.all_gather(signatures, signature)
    if not all(torch.equal(signature, peer) for peer in signatures):
        raise ValueError("ranks disagree on expert layout, dtype or routing configuration")

    ids = routes.indices.flatten()
    owner = ids // len(local)
    order = owner.argsort(stable=True)
    counts = torch.bincount(owner, minlength=world)
    returned = torch.empty_like(counts)
    dist.all_to_all_single(returned, counts)
    send, receive = counts.tolist(), returned.tolist()
    # Transport weights in FP32 independently of the activation precision.
    rows = _transfer(x[order // routes.indices.shape[1]], send, receive)
    selected = _transfer(ids[order] % len(local), send, receive)
    weights = _transfer(routes.weights.flatten()[order], send, receive)
    local_values = _assignments(rows, selected, weights, local, limit)
    received = _transfer(local_values, receive, send)
    slots = torch.empty_like(received)
    slots[order] = received
    result = _merge(x, routes, slots, shared, limit)
    return Exchange(result, tuple(send), tuple(receive))
