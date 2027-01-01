"""M6-A. Offline tiny CPU baseline, no cross-request reuse or speculative decoding.

Run with OMP_NUM_THREADS=1 python -m tools.m6.baseline --output work/m6/baseline.json
Each workload starts empty and finishes one request before starting the next.
The reference counts matching prompt tokens only, with unlimited capacity and
no eviction. It neither predicts runtime savings nor measures real cache hits.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse, save_tiny
from tools.common.version import read_version, sha256_text

BLOCK_SIZE = 16
PARAMS = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)


@dataclass(frozen=True)
class Case:
    name: str
    scope: str
    prompt_ids: tuple[int, ...]


def workloads() -> dict[str, tuple[Case, ...]]:
    """ASCII bytes used directly as valid tiny IDs, not production tokenization."""

    def case(name, text, scope="a"):
        return Case(name, scope, tuple(text.encode("ascii")))

    def shared(name, prefix, suffixes):
        return tuple(case(f"{name}-{i}", prefix + s) for i, s in enumerate(suffixes))

    system = (
        "System: Answer in one sentence. Cite the source and say when uncertain. "
        "Do not guess missing details.\nUser: "
    )
    tools = (
        'Tools: [{"name":"weather","parameters":{"type":"object","properties":'
        '{"city":{"type":"string"},"day":{"type":"string"}},"required":["city"]}}]\nCity: '
    )
    # A shared document long enough to wrap the 2,048-position Muse window.
    doc = "".join(f"Row {i:03d}: item {i * 3:03d}, price {i + 1:03d}.\n" for i in range(80))
    turns = tuple(f"User: Where is order {i}?\nAssistant: In warehouse {i}.\n" for i in range(4))
    mixed = system + "Where is my package?"  # 128 IDs, exact block boundary
    return {
        "system": shared("system", system, ("Hours?", "Location?", "Returns?", "Delivery?")),
        "tool": shared("tool", tools, ("Taipei", "Tokyo", "London", "Paris")),
        "rag": shared("rag", doc, ("First price?", "Last price?", "Row 7?", "Item 012?")),
        "chat": tuple(
            case(f"chat-{i}", "".join(turns[:i]) + f"User: Where is order {i}?\n") for i in range(4)
        ),
        "zero": shared(
            "zero",
            "",
            (
                "Write a short poem.",
                "Explain the weather.",
                "Make a packing list.",
                "Summarize this call.",
            ),
        ),
        "mixed": (
            case("original", mixed),
            case("one-token-change", mixed[:64] + "!" + mixed[65:]),
            case("other-scope", mixed, "b"),
            case("repeat", mixed),
        ),
    }


def ideal_hits(cases: tuple[Case, ...], block_size: int = BLOCK_SIZE) -> list[int]:
    """Exact prefix comparison, independent of any cache index or hash.

    A completed prompt supplies all its full blocks. The current request must
    still process at least the last token to compute its first output logits.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    hits = []
    for i, case in enumerate(cases):
        if not case.prompt_ids:
            raise ValueError("empty prompt")
        best = 0
        for old in cases[:i]:
            if case.scope != old.scope:
                continue
            count = 0
            for a, b in zip(case.prompt_ids[:-1], old.prompt_ids, strict=False):
                if a != b:
                    break
                count += 1
            best = max(best, count)
        hits.append(best // block_size * block_size)
    return hits


def tiny_model(name: str):
    """Regenerate seed-0 weights locally without depending on a snapshot."""
    with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
        root = Path(directory)
        if name == "muse":
            build_tiny_muse(seed=0).save_pretrained(root)
            return MuseForCausalLM(load_muse(root))
        if name == "qwen3_8":
            save_tiny(name, root, seed=0)
            return load_qwen3_8(root, torch.float32, request_local=True)[0]
        raise ValueError(name)


def replay(model, cases: tuple[Case, ...], block_size: int = BLOCK_SIZE) -> list[dict]:
    """Serial, unchunked. Time submission through first token and completion."""
    limit = max(len(case.prompt_ids) for case in cases) + PARAMS.max_tokens
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=(limit + block_size - 1) // block_size,
            block_size=block_size,
            scheduler=SchedulerConfig(max_num_seqs=1, max_model_len=limit),
        ),
    )
    rows = []
    for case in cases:
        ids = list(case.prompt_ids)
        started = perf_counter()
        seq = engine.add_request(ids, PARAMS)
        for n in range(1, PARAMS.max_tokens + 1):
            engine.step()
            now = perf_counter()
            if n == 1:
                first = now
            if seq.error or len(seq.output_ids) != n or seq.num_preemptions:
                raise RuntimeError(f"{case.name}: unexpected greedy step {n}") from seq.error
        if seq.finish_reason != "length" or engine.has_unfinished():
            raise RuntimeError(f"{case.name}: incomplete request")
        engine.cache.check_idle()
        rows.append(
            {
                "name": case.name,
                "output_ids": seq.output_ids,
                "ttft_ms": (first - started) * 1000,
                "latency_ms": (now - started) * 1000,
            }
        )
    return rows


def baseline(block_size: int = BLOCK_SIZE) -> dict:
    groups = workloads()
    results = {}
    for name, cases in groups.items():
        hits = ideal_hits(cases, block_size)
        total = sum(len(c.prompt_ids) for c in cases)
        results[name] = {
            "cases": [
                asdict(c) | {"ideal_hit_tokens": h} for c, h in zip(cases, hits, strict=True)
            ],
            "prompt_tokens": total,
            "ideal_hit_tokens": sum(hits),
            "ideal_hit_rate": sum(hits) / total,
            "cache_off": {},
        }
    for model_name in ("muse", "qwen3_8"):
        model = tiny_model(model_name)
        # Exclude model loading and one unmeasured warmup on a separate engine.
        replay(model, groups["zero"][:1], block_size)
        for name, cases in groups.items():
            results[name]["cache_off"][model_name] = replay(model, cases, block_size)
    trace = {k: [asdict(c) for c in cases] for k, cases in groups.items()}
    return {
        "version": read_version(),
        "trace_sha256": sha256_text(json.dumps(trace)),
        "mode": "tiny-cpu-fp32-serial",
        "threads": torch.get_num_threads(),
        "seed": 0,
        "block_size": block_size,
        "output_tokens": PARAMS.max_tokens,
        "prefix_caching": False,
        "limits": "Synthetic IDs, one pass. Unlimited prompt-only ideal hits, not measured hits. GPU, release weights, speedup and vLLM unverified.",
        "workloads": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/m6/baseline.json"))
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = baseline(args.block_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
