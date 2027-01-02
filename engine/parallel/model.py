"""Offline TP for the existing tiny text models, CPU FP32 and Gloo only.

The model-specific references are those used by engine.parallel.layers.
Use PyTorch 2.15.0 distributed.all_reduce to add output projections before
each residual. Each process schedules the same requests deterministically.
Embeddings, logits and residuals remain replicated.
"""

import torch
import torch.distributed as dist

from engine.kernels.reference.muse import MuseOps
from engine.loader.muse import MuseWeights
from engine.models.muse import MuseForCausalLM
from engine.models.qwen3_8 import Qwen3_8ForCausalLM
from engine.parallel.layers import ShardPlan


def _sum(projected):
    dist.all_reduce(projected)
    return projected


def _combine_qwen(module, args, output):
    return _sum(output)


class _ParallelMuseOps(MuseOps):
    def combine(self, projected):
        return _sum(projected)


def shard_model(model):
    """Build a private model from a full, already loaded tiny reference.

    Call once per rank inside run_workers. The same model, requests and
    deterministic greedy settings are required on all ranks.
    """
    if not dist.is_initialized() or dist.get_backend() != "gloo":
        raise ValueError("requires an active Gloo worker")
    if not isinstance(model, (Qwen3_8ForCausalLM, MuseForCausalLM)):
        raise ValueError("expected a Qwen or Muse text model")
    if model.device.type != "cpu" or model.dtype != torch.float32:
        raise ValueError("only CPU FP32 is supported")
    qwen = isinstance(model, Qwen3_8ForCausalLM)
    cfg = model.cfg
    if (
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.vocab_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.intermediate_size,
        cfg.head_dim,
    ) != ((64, 8, 512, 6, 2, 128, 16) if qwen else (64, 4, 256, 4, 2, 128, 8)):
        raise ValueError("only the unpartitioned tiny checkpoints are supported")
    plan = ShardPlan.for_model(cfg, dist.get_rank(), dist.get_world_size())
    local = plan.local_config(cfg)
    if qwen:
        if (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.conv_kernel_size,
        ) != (4, 12, 8, 8, 4):
            raise ValueError("expected tiny Qwen GDN dimensions")
        if not model.request_local or model.decode_graphs is not None:
            raise ValueError("Qwen requires request_local without graphs")
        with torch.device("meta"):
            shard = Qwen3_8ForCausalLM(local, model.K, request_local=True)
        shard.load_state_dict(plan.weights(cfg, model.state_dict()), assign=True, strict=True)
        for layer in shard.layers:
            attention = layer.linear_attn if layer.is_linear else layer.self_attn
            attention.register_forward_hook(_combine_qwen)
            layer.mlp.register_forward_hook(_combine_qwen)
        return shard.eval()

    if model.skip_visible_mask:
        raise ValueError("requires the reference Muse mask")
    weights = MuseWeights(local, plan.weights(cfg, model.ops.state), 0)
    shard = MuseForCausalLM(weights, skip_visible_mask=model.skip_visible_mask)
    shard.ops = _ParallelMuseOps(weights)
    return shard
