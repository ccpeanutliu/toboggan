"""Offline weight-only screening. Decode into dense weights once per candidate.

Timing after conversion isolates dense inference. It cannot demonstrate native
low-precision speedups or resident memory savings. Local checkpoints only.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch

from engine.cache.contiguous import SequenceCache
from engine.core.sequence import Batch
from engine.frontend.tokenizer import Tokenizer
from engine.kernels.reference.quant_linear import quantize_fp8
from engine.loader.fp4 import quantize_fp4
from engine.loader.safetensors import load_qwen3_8
from tools.m7.capacity import eligible
from tools.m7.quality import compare

CASES = {
    "chatbot": "User: Please explain why water freezes.\nAssistant: At low temperatures, water molecules form a crystal.",
    "rag": "Document: Ada has a red bag. Ming has a blue bag.\nQuestion: What color is Ming's bag?\nAnswer: Blue.",
    "batch": "Case 1: 1+2=3\nCase 2: 3+4=7\nCase 3: 5+6=11\nCase 4: 6+7=13",
    "tool": 'Reply with JSON for weather in Taipei.\n{"name":"weather","city":"Taipei"}',
}


def clock(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def project(model, kind):
    if kind not in ("dense", "fp8", "fp4"):
        raise ValueError("unknown encoding")
    packed = dense = count = 0
    for name, p in model.named_parameters():
        dense += p.nbytes
        if kind == "dense" or not eligible(name, p.shape) or p.shape[1] % 32:
            packed += p.nbytes
            continue
        w = quantize_fp8(p, (32, 32), ue8m0=True) if kind == "fp8" else quantize_fp4(p)
        packed += w.nbytes
        p.copy_(w.dequantize(p.dtype))
        count += 1
    return dict(converted=count, dense_bytes=dense, encoded_bytes=packed)


def score(model, ids):
    cache = SequenceCache.for_model(model, len(ids))
    h = model.forward(
        Batch.single(ids[:-1], 0, True, device=model.device), cache, all_positions=True
    )
    return model.logits(h).float().cpu()


def generate(model, ids, device, limit=8):
    cache = SequenceCache.for_model(model, len(ids) + limit)
    start = clock(device)
    reason = "length"
    out = []
    for i in range(limit):
        batch = Batch.single(out[-1:] if i else ids, cache.num_tokens, not i, device=model.device)
        h = model.forward(batch, cache)
        token = int(model.logits(h).float().argmax(-1).item())
        out.append(token)
        if not i:
            first = clock(device)
        if token in model.cfg.eos_token_ids:
            reason = "stop"
            break
    elapsed = clock(device) - start
    return dict(
        ids=out, reason=reason, ttft_ms=1000 * (first - start), tokens_per_second=len(out) / elapsed
    )


@torch.inference_mode()
def run(path, device):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("expected native BF16 CUDA")
    tok = Tokenizer(path)
    inputs = {k: tok.encode(v, add_special_tokens=False) for k, v in CASES.items()}
    base = {}
    reports = {}
    for kind in ("dense", "fp8", "fp4"):
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, _ = load_qwen3_8(path, dtype, device)
        start = clock(device)
        size = project(model, kind)
        conversion = clock(device) - start
        if kind != "dense" and not size["converted"]:
            raise ValueError("no eligible projections")
        cases = {}
        for label, ids in inputs.items():
            logits = score(model, ids)
            if kind == "dense":
                base[label] = logits
            metrics = compare(base[label], logits, torch.tensor(ids[1:]))
            prefix = ids[: max(1, len(ids) // 2)]
            generate(model, prefix, device)
            runs = [generate(model, prefix, device) for _ in range(3)]
            expected = reports.get("dense", {}).get("cases", {}).get(label, {}).get("runs", runs)[0]
            same = all(
                (r["ids"], r["reason"]) == (expected["ids"], expected["reason"]) for r in runs
            )
            cases[label] = dict(metrics=metrics, runs=runs, generated_match=same)
        tool_prefix = tok.encode(
            'Weather in London\n{"name":"weather","city":"London"}\nWeather in Taipei\n',
            add_special_tokens=False,
        )
        probe = generate(model, tool_prefix, device, limit=24)
        line = tok.decode(probe["ids"], skip_special_tokens=True).strip().split("\n")[0]
        try:
            correct = json.loads(line) == {"name": "weather", "city": "Taipei"}
        except ValueError:
            correct = False
        reports[kind] = dict(
            tool_example=dict(ids=probe["ids"], first_line=line, exact_object=correct),
            size=size,
            conversion_s=conversion,
            cases=cases,
            peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        del model
    return dict(
        device=device,
        dtype=str(dtype),
        torch=str(torch.__version__),
        inputs=inputs,
        reports=reports,
        release_qualified=False,
        limits="Toy contexts, one JSON completion only, no semantic or live tool validation. Converted weights expanded into dense storage before timing. CUDA peak includes conversion.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--model-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.model_dir, a.device), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
