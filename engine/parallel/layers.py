"""Per-rank attention heads, GDN state and feed-forward projections.

Layouts follow transformers 5.27.0 modeling_qwen3_5.py (Qwen3_5Attention,
Qwen3_5GatedDeltaNet and Qwen3_5MLP) and modeling_muse_glimmer.py
(MuseGlimmerTextAttention and MuseGlimmerTextDecoderLayer). Cutting the
existing reference modules leaves their local math and cache API intact.
"""

from copy import copy
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from engine.models.config import Qwen3_8Config
from engine.parallel.linear import LinearShard, _check_layout


@dataclass(frozen=True)
class ShardPlan:
    rank: int
    size: int
    queries: range
    keys: range

    @classmethod
    def for_model(cls, cfg, rank: int, size: int):
        """Keep Q heads attached to their KV group, replicating KV where needed.

        Tiny Qwen has six query heads and two KV pairs. Four ranks get
        2, 1, 2, 1 queries with KV owners 0, 0, 1, 1, respectively.
        """
        _check_layout(rank, size)
        q, k = cfg.num_attention_heads, cfg.num_key_value_heads
        if k < 1 or q % k or q < size or cfg.intermediate_size % size:
            raise ValueError("unsupported head or MLP split")
        if isinstance(cfg, Qwen3_8Config) and (
            cfg.linear_num_key_heads < 1
            or cfg.linear_num_value_heads < 1
            or cfg.linear_num_key_heads % size
            or cfg.linear_num_value_heads % cfg.linear_num_key_heads
        ):
            raise ValueError("unsupported GDN split")
        if k % size == 0:
            return cls(
                rank,
                size,
                range(rank * q // size, (rank + 1) * q // size),
                range(rank * k // size, (rank + 1) * k // size),
            )
        if size % k:
            raise ValueError("unsupported KV replication")
        copies = size // k
        group, replica = divmod(rank, copies)
        width, extra = divmod(q // k, copies)
        start = group * (q // k) + replica * width + min(extra, replica)
        return cls(
            rank, size, range(start, start + width + int(replica < extra)), range(group, group + 1)
        )

    def local_config(self, cfg):
        """Use local head counts to size both private GDN slots and KV caches."""
        if self != ShardPlan.for_model(cfg, self.rank, self.size):
            raise ValueError("head plan does not match model")
        local = dict(
            num_attention_heads=len(self.queries),
            num_key_value_heads=len(self.keys),
            intermediate_size=cfg.intermediate_size // self.size,
        )
        if isinstance(cfg, Qwen3_8Config):
            return replace(
                cfg,
                **local,
                linear_num_key_heads=cfg.linear_num_key_heads // self.size,
                linear_num_value_heads=cfg.linear_num_value_heads // self.size,
            )
        result = copy(cfg)
        for key, value in local.items():
            setattr(result, key, value)
        return result

    def packed_gdn(self, cfg: Qwen3_8Config, tensor: Tensor) -> Tensor:
        """The leading dimension is [all Q | all K | all V], including conv history."""
        dims = (cfg.linear_key_dim, cfg.linear_key_dim, cfg.linear_value_dim)
        if tensor.shape[0] != sum(dims) or any(d % self.size for d in dims):
            raise ValueError("invalid GDN channels")
        return torch.cat([part.chunk(self.size, 0)[self.rank] for part in tensor.split(dims, 0)])

    def _slice(self, cfg, name: str, tensor: Tensor) -> Tensor:
        """Only replicated values (norm, embeddings, LM head) bypass partitioning."""
        if name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")):
            layout = "row" if name.endswith("down_proj.weight") else "column"
            return LinearShard.from_full(tensor, None, layout, self.rank, self.size).weight
        if ".self_attn." in name:
            q, k, d = self.queries, self.keys, cfg.head_dim
            if name.endswith(("k_proj.weight", "v_proj.weight")):
                return tensor[k.start * d : k.stop * d]
            if name.endswith(("q_proj.weight", "gate_proj.weight")):
                # Qwen interleaves Q and gate per head. Muse stores them separately.
                width = 2 * d if isinstance(cfg, Qwen3_8Config) else d
                return tensor[q.start * width : q.stop * width]
            if name.endswith("o_proj.weight"):
                return tensor[:, q.start * d : q.stop * d]
        if ".linear_attn." in name:
            if name.endswith(("in_proj_qkv.weight", "conv1d.weight")):
                return self.packed_gdn(cfg, tensor)
            if name.endswith(
                ("in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "A_log", "dt_bias")
            ):
                return tensor.chunk(self.size, 0)[self.rank]
            if name.endswith("out_proj.weight"):
                return tensor.chunk(self.size, 1)[self.rank]
        if name in ("embed_tokens.weight", "norm.weight", "lm_head.weight") or name.endswith(
            "norm.weight"
        ):
            return tensor
        raise ValueError(f"unrecognized parameter {name}")

    def weights(self, cfg, state: dict[str, Tensor]) -> dict[str, Tensor]:
        """Copy each slice so the original storage may be released by the caller."""
        self.local_config(cfg)
        result = {}
        for name, tensor in state.items():
            part = self._slice(cfg, name, tensor.detach())
            result[name] = part.clone(memory_format=torch.contiguous_format)
        return result
