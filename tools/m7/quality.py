"""Fixed M7-A screening metrics on identical next-token contexts."""

import math

import torch


def compare(reference, candidate, targets):
    if (
        reference.ndim != 2
        or reference.shape != candidate.shape
        or reference.shape[1] < 5
        or reference.shape[0] == 0
        or targets.shape != (reference.shape[0],)
        or targets.dtype != torch.long
        or torch.any((targets < 0) | (targets >= reference.shape[1]))
    ):
        raise ValueError("expected aligned logits and one target per row")
    ref, got = reference.float(), candidate.float()
    norm = torch.linalg.vector_norm(ref)
    if not norm.isfinite() or norm <= 0 or not torch.isfinite(got).all():
        raise ValueError("missing denominator or invalid logits")
    top = ref.topk(5).indices
    ck = got.topk(5).indices
    loss = torch.nn.functional.cross_entropy
    base, quant = loss(ref, targets), loss(got, targets)
    delta = got - ref
    metrics = dict(
        positions=len(targets),
        relative_l2=float(torch.linalg.vector_norm(delta) / norm),
        max_abs=float(delta.abs().max()),
        top1=float((ref.argmax(1) == got.argmax(1)).double().mean()),
        top5=float((top[:, :, None] == ck[:, None, :]).any(2).double().mean()),
        reference_ppl=float(base.double().exp()),
        candidate_ppl=float(quant.double().exp()),
        ppl_change=float((quant - base).double().expm1()),
    )
    if not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError("nonfinite metrics")
    metrics["numerical_screen"] = (
        metrics["top1"] >= 0.95
        and metrics["top5"] >= 0.90
        and metrics["relative_l2"] <= 0.05
        and metrics["ppl_change"] <= 0.02
    )
    return metrics
