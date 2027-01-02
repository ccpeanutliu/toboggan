"""Compare tiny greedy execution with TP 1, 2 and 4 on real Gloo workers.

python -m tools.m7.tp --output work/m7/tp.json
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from engine.cache.contiguous import SequenceCache
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import Batch, SamplingParams
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from engine.parallel.model import shard_model
from engine.parallel.workers import run_workers
from tests.support.tiny import build_tiny_muse, save_tiny


def _load(root):
    yield "qwen", load_qwen3_8(root / "qwen", torch.float32, request_local=True)[0]
    yield "muse", MuseForCausalLM(load_muse(root / "muse", torch.float32))


@torch.inference_mode()
def _observe(model):
    # Independent, non-paged score probe plus actual paged generation.
    prompts = [[4 + i, 57, 9] * (i + 1) for i in range(8)]
    cache = SequenceCache.for_model(model, 16)
    scores = []
    for ids in (prompts[0], [32], [71]):
        batch = Batch.single(ids, cache.num_tokens, not cache.num_tokens)
        logits = model.logits(model.forward(batch, cache))
        scores.append(logits[0].tolist())
    result = {}
    for n in (1, 2, 4, 8):
        engine = LLMEngine(
            model,
            EngineConfig(
                num_kv_blocks=32, scheduler=SchedulerConfig(max_num_seqs=n, max_model_len=48)
            ),
        )
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        pending = [engine.add_request(p, params) for p in prompts[:n]]
        peak = 0
        while engine.has_unfinished():
            engine.step()
            if not engine.last_step_ran or any(s.error for s in pending):
                raise RuntimeError("TP generation failed")
            peak = max(peak, sum(len(s.output_ids) > 1 for s in engine.last_batch))
        engine.cache.check_idle()
        if peak != n or any(s.finish_reason != "length" or len(s.output_ids) != 8 for s in pending):
            raise RuntimeError("TP failed to decode full batch")
        result[str(n)] = {
            "output_ids": [s.output_ids for s in pending],
            "finish_reason": [s.finish_reason for s in pending],
            "peak_joint": peak,
        }
    return {"scores": scores, "batches": result, "kv_heads": model.cache_spec.kv_heads}


def _worker(rank, size, root):
    return {k: _observe(shard_model(m)) for k, m in _load(root)}


def _compare(reference, observations):
    if not observations:
        raise ValueError("no observations")
    checks = {}
    for name, control in reference.items():
        scores = torch.tensor(control["scores"])
        worst = 0.0
        passed = True
        for row in observations:
            observed = row[name]
            actual = torch.tensor(observed["scores"])
            if actual.shape != scores.shape:
                raise ValueError("unexpected score shape")
            worst = max(worst, (actual - scores).abs().max().item())
            passed &= torch.allclose(actual, scores, rtol=1e-5, atol=1e-5)
            passed &= observed["batches"] == control["batches"]
        checks[name] = dict(
            passed=passed,
            max_abs_logit_error=worst,
            kv_heads=[row[name]["kv_heads"] for row in observations],
            batches=observations[0][name]["batches"],
        )
    return checks


def run():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_tiny("qwen3_8", root / "qwen", seed=0)
        build_tiny_muse(seed=0).save_pretrained(root / "muse")
        ref = {name: _observe(model) for name, model in _load(root)}
        checks = {
            str(n): _compare(ref, run_workers(n, _worker, root, timeout=120)) for n in (1, 2, 4)
        }
    return {
        "passed": all(r["passed"] for models in checks.values() for r in models.values()),
        "torch": str(torch.__version__),
        "backend": "gloo",
        "device": "cpu",
        "dtype": "float32",
        "seed": 0,
        "results": checks,
        "reference": {k: v["batches"] for k, v in ref.items()},
        "limits": "Tiny FP32, full checkpoint loaded on each rank. No GPU or throughput claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/m7/tp.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('{"passed":false,"complete":false}\n')
    torch.set_num_threads(1)
    report = run()
    args.output.write_text(
        json.dumps(report | {"complete": True}, indent=2, allow_nan=False) + "\n"
    )
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
