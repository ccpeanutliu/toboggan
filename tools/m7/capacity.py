"""Text parameter and paged-cache budget, without materializing weights.

Sources: engine.models.qwen3_8, engine.cache.muse, Transformers 5.27.0
MuseGlimmerForConditionalGeneration. FP8 tile and FP4 group layouts follow
DeepSeek-V4.1-Flash-1214 8108c1f inference/model.py Linear. Hypothetical
storage only: no conversion, native kernel or memory fit is inferred.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch

from engine.cache.muse import muse_cache_spec
from engine.kernels.registry import DEFAULT_PREFER, resolve
from engine.models.config import Qwen3_8Config
from engine.models.qwen3_8 import Qwen3_8ForCausalLM

PROJECTION = re.compile(r"layers\.\d+\.(?:mlp|self_attn|linear_attn)\.\w*proj\w*\.weight")


def eligible(name, shape):
    return len(shape) == 2 and PROJECTION.fullmatch(name) is not None


def layout(root, family):
    if family == "muse":
        from engine.loader.muse import MuseGlimmerForConditionalGeneration, _config

        config = _config(root)
        with torch.device("meta"):
            weights = MuseGlimmerForConditionalGeneration(config).state_dict()
        prefix = "model.language_model."
        shapes = {
            k.removeprefix(prefix): tuple(v.shape)
            for k, v in weights.items()
            if k.startswith(prefix) or k == "lm_head.weight"
        }
        return shapes, muse_cache_spec(config.text_config, torch.bfloat16)
    if family != "qwen":
        raise ValueError("expected muse or qwen")
    cfg = Qwen3_8Config.from_dir(root)
    with torch.device("meta"):
        model = Qwen3_8ForCausalLM(cfg, resolve("cpu", DEFAULT_PREFER)).to(dtype=torch.bfloat16)
    return {k: tuple(v.shape) for k, v in model.named_parameters()}, model.cache_spec


def inventory(shapes, spec, *, context, batch, workspace_bytes, block=16):
    if (
        any(type(x) is not int or x < 1 for x in (context, batch, block))
        or type(workspace_bytes) is not int
        or workspace_bytes < 0
    ):
        raise ValueError("invalid size")
    layers = {}
    for name, shape in shapes.items():
        key = name.split(".")[1] if name.startswith("layers.") else "other"
        row = layers.setdefault(key, Counter())
        count = math.prod(shape)
        row["bf16"] += count * 2
        if eligible(name, shape) and shape[1] % 32 == 0:
            out, inner = shape
            row["candidates"] += 1
            row["fp8"] += count
            row["fp8_scales"] += ((out + 31) // 32) * ((inner + 31) // 32)
            row["fp4"] += count // 2
            row["fp4_scales"] += count // 32
        else:
            row["unchanged"] += count * 2
    totals = sum(layers.values(), Counter())
    pages = (context + block - 1) // block * batch
    kv = pages * block * spec.kv_bytes_per_token
    states = batch * spec.state_bytes_per_seq
    weights = {
        "bf16": totals["bf16"],
        **{
            kind: totals["unchanged"] + totals[kind] + totals[kind + "_scales"]
            for kind in ("fp8", "fp4")
        },
    }
    return dict(
        layers=layers,
        parameter_bytes=weights,
        candidates=totals["candidates"],
        kv_bytes=kv,
        state_bytes=states,
        workspace_reserve_bytes=workspace_bytes,
        total_bytes={k: v + kv + states + workspace_bytes for k, v in weights.items()},
        block=block,
        context=context,
        batch=batch,
        measured_peak=False,
        limits="Text shapes only. BF16 base, aligned projections and one-byte scales. Reserve is user-supplied. Excludes allocator, communication, prefix snapshots and transient conversion.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=("qwen", "muse"), required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workspace-mib", type=int, required=True)
    a = p.parse_args()
    print(
        json.dumps(
            inventory(
                *layout(a.model_dir, a.model),
                context=a.context,
                batch=a.batch,
                workspace_bytes=a.workspace_mib * 2**20,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
