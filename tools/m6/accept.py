"""Offline M6 cross-request prefix acceptance. This does not replace M5-K.

python -m tools.m6.accept --model tiny-muse --model-dir work/muse-golden
python -m tools.m6.accept --model tiny-qwen
"""

import argparse
import gc
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from engine.cache.prefix import ExactPromptStore
from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams, Sequence
from engine.frontend.tokenizer import Tokenizer
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.config import Qwen3_8Config
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse, save_tiny
from tools.common.version import read_version, sha256_text
from tools.golden.muse_prompts import CASE_IDS, TOKEN_COUNTS, muse_cases
from tools.golden.prompts import LONG_PROMPT_IDS, PROMPTS
from tools.layerdiff.diff import encode_prompt
from tools.layerdiff.muse import verify_golden
from tools.muse_batch import STEPS, _first_difference
from tools.muse_preflight import inspect_release
from tools.verify_a100.__main__ import MODEL, configuration, inspect_model

MODELS = ("tiny-muse", "tiny-qwen", "muse", "qwen")
BLOCK = 16
PARAMS = SamplingParams(temperature=0, ignore_eos=True, max_tokens=STEPS)


def _digest(data):
    return sha256_text(json.dumps(data, separators=(",", ":")))


def _qwen_inputs(root):
    settings = tomllib.loads(configuration(root, root))["models"][MODEL]["golden"]
    tok = Tokenizer(root)
    return {p.id: encode_prompt(tok, p, settings["thinking"]) for p in PROMPTS}


def _load(name, root, device):
    tiny = name.startswith("tiny-")
    if not tiny and (root is None or device != "cuda"):
        raise ValueError("release models require --model-dir and --device cuda")
    if device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("CUDA with native BF16 required")
    if root is not None and not root.is_dir():
        raise ValueError("expected a local model directory")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    with TemporaryDirectory() as tmp:
        if not tiny:
            info = inspect_release(root) if name == "muse" else inspect_model(root)
            weight_bytes = info["text_bf16_bytes"] if name == "muse" else info["bytes"]
            if weight_bytes > torch.cuda.mem_get_info()[0] * 0.9:
                raise ValueError("insufficient GPU space for release weights")
            source = "M5-K Muse release" if name == "muse" else "verify_a100 Qwen release"
        elif name == "tiny-muse":
            if root is None:
                gen = torch.Generator().manual_seed(0)
                prompts = {
                    k: torch.randint(4, 254, (n,), generator=gen).tolist()
                    for k, n in TOKEN_COUNTS.items()
                }
                root = Path(tmp)
                build_tiny_muse().save_pretrained(root)
                source = "synthetic tiny Muse IDs, seed 0, matching M5 lengths"
            else:
                _, prompts = verify_golden(root)
                root = root / "model"
                source = "verified tiny Muse M5-B golden"
        else:
            if root is None:
                root = save_tiny("qwen3_8", Path(tmp))
            cfg = Qwen3_8Config.from_dir(root)
            if (cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size) != (64, 8, 512):
                raise ValueError("expected tiny Qwen weights")
            source = "tiny Qwen tokenizer, verify_a100 prompts"
        if name.endswith("muse"):
            if not tiny:
                prompts = muse_cases(root)
            model = MuseForCausalLM(load_muse(root, dtype, device))
        else:
            prompts = _qwen_inputs(root)
            model, _ = load_qwen3_8(root, dtype, device, request_local=True)
    return model, prompts, source


def _engine(model, inputs, slots, interval):
    # Enough pages for the largest resident set plus two retained checkpoints.
    # Account the full state for each checkpoint even if its ring is shorter.
    gc.collect()
    lengths = sorted((len(ids) + STEPS for ids in inputs), reverse=True)
    pages = sum(-(-n // BLOCK) for n in lengths[:slots])
    entries = 2 if interval else 0
    pages += entries * (-(-lengths[0] // BLOCK))
    spec = model.cache_spec
    needed = pages * BLOCK * spec.kv_bytes_per_token + (slots + entries) * spec.state_bytes_per_seq
    if model.dtype != torch.float32:
        needed += entries * (
            BLOCK * spec.kv_bytes_per_token + model.cfg.hidden_size * model.dtype.itemsize
        )
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        if needed > free * 0.6:
            raise ValueError("cache budget exceeds 60% of available GPU space")
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=pages,
            block_size=BLOCK,
            prefix_entries=entries,
            prefix_interval=interval or 128,
            scheduler=SchedulerConfig(max_num_seqs=slots, max_model_len=lengths[0]),
        ),
    )
    return engine, needed


def _alone(model, prompts):
    engine, _ = _engine(model, prompts.values(), 1, None)
    answers = {}
    for name, ids in prompts.items():
        (seq,) = engine.generate([ids], PARAMS)
        engine.cache.check_idle()
        if seq.error or seq.finish_reason != "length" or len(seq.output_ids) != STEPS:
            raise RuntimeError(f"invalid cache-off reference: {name}") from seq.error
        answers[name] = seq.output_ids
    return answers


def _prime(engine, ids):
    (seed,) = engine.generate([ids], SamplingParams(temperature=0, max_tokens=1, ignore_eos=True))
    if seed.error or seed.finish_reason != "length":
        raise RuntimeError("failed to prime cache") from seed.error
    # The same IDs in another scope must miss, even with resident pages.
    cm = engine.cache
    other = Sequence(ids, prefix_scope="other")
    cm.allocate(other, len(ids))
    try:
        return cm.prefix.restore(other) == 0 and other.num_computed == 0
    finally:
        cm.free(other)


def _sweep(model, prompts, alone, order, concurrency, interval):
    slots = min(concurrency, len(order))
    engine, needed = _engine(model, [prompts[k] for k in order], slots, interval)
    warm = next((k for k in order if len(prompts[k]) > interval), None)
    isolated = warm is not None and _prime(engine, prompts[warm])
    requests = {engine.add_request(prompts[k], PARAMS): k for k in order}
    joint = dict.fromkeys(order, 0)
    peak = 0
    budget = sum(STEPS + len(prompts[k]) // interval + 1 for k in order)
    while engine.has_unfinished():
        before = {s: len(s.output_ids) for s in requests}
        engine.step()
        if not engine.last_step_ran or engine.num_steps > budget:
            raise RuntimeError("stalled prefix sweep")
        decoding = {requests[s] for s in engine.last_batch if 0 < before[s] < len(s.output_ids)}
        peak = max(peak, len(decoding))
        if len(decoding) > 1:
            for k in decoding:
                if k not in LONG_PROMPT_IDS or decoding.difference(LONG_PROMPT_IDS):
                    joint[k] += 1
    engine.cache.prefix.clear()
    engine.cache.check_idle()
    cases = {}
    for seq, name in requests.items():
        diff = _first_difference(alone[name], seq.output_ids)
        passed = (
            seq.finished
            and seq.error is None
            and seq.finish_reason == "length"
            and seq.prompt_ids == prompts[name]
            and diff is None
            and joint[name] > 0
            and all(type(i) is int and 0 <= i < model.cfg.vocab_size for i in seq.output_ids)
        )
        cases[name] = {
            "passed": passed,
            "first_diff": diff,
            "output_ids": seq.output_ids,
            "finish_reason": seq.finish_reason,
            "joint_decode_steps": joint[name],
            "hit_tokens": seq.prefix_hit_tokens,
            "error": None if seq.error is None else type(seq.error).__name__,
        }
    same = sum(r["passed"] for r in cases.values())
    exact = isinstance(engine.cache.prefix, ExactPromptStore)
    hit = warm is not None and cases[warm]["hit_tokens"] == (
        len(prompts[warm]) if exact else (len(prompts[warm]) - 1) // interval * interval
    )
    return {
        "passed": same == len(order) and isolated and hit and peak == slots,
        "same": same,
        "peak_decode_batch": peak,
        "concurrency": concurrency,
        "cache_budget_bytes": needed,
        "warm_case": warm,
        "scope_isolated": isolated,
        "warm_hit": hit,
        "reuse": "exact_prompt" if exact else "prefix",
        "idle_after_clear": True,
        "cases": cases,
    }


@torch.inference_mode()
def run(name, root=None, device="cpu", interval=128):
    if (
        name not in MODELS
        or device not in ("cpu", "cuda")
        or not 64 <= interval <= 8192
        or interval % 64
    ):
        raise ValueError("expected a supported model, device and aligned interval")
    model, prompts, source = _load(name, root, device)
    expected = CASE_IDS if name.endswith("muse") else tuple(p.id for p in PROMPTS)
    if tuple(prompts) != expected or any(not ids for ids in prompts.values()):
        raise ValueError("incomplete or reordered input inventory")
    if max(map(len, prompts.values())) + STEPS > model.cfg.max_position_embeddings:
        raise ValueError("test exceeds the model context limit")
    short = tuple(k for k in prompts if k not in LONG_PROMPT_IDS)
    longest, other = sorted(LONG_PROMPT_IDS, key=lambda k: len(prompts[k]), reverse=True)
    orders = {
        "forward": short,
        "reverse": short[::-1],
        "long": (longest, "raw_one_word", other, "chat_zh"),
    }
    alone = _alone(model, prompts)
    sweeps = {}
    for n in (2, 4, 8):
        sweeps[str(n)] = {
            key: _sweep(model, prompts, alone, order, n, interval) for key, order in orders.items()
        }
    return {
        "passed": all(s["passed"] for group in sweeps.values() for s in group.values()),
        "model": name,
        "input_source": source,
        "device": device,
        "dtype": str(model.dtype),
        "version": read_version(),
        "torch": str(torch.__version__),
        "steps": STEPS,
        "interval": interval,
        "case_set_sha256": _digest(prompts),
        "inputs": {k: {"tokens": len(v), "sha256": _digest(v)} for k, v in prompts.items()},
        "alone": alone,
        "sweeps": sweeps,
        "limits": "Engine invariance only. No HF equivalence, M5-K gate or vLLM performance claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--interval", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("work/m6/accept.json"))
    args = parser.parse_args()
    if args.model_dir and args.output.resolve().is_relative_to(args.model_dir.resolve()):
        parser.error("keep output outside the model directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('{"passed":false,"complete":false}\n')
    torch.set_num_threads(1)
    report = run(args.model, args.model_dir, args.device, args.interval)
    args.output.write_text(json.dumps(report | {"complete": True}, indent=2) + "\n")
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
