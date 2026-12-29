"""M4-F: compare GDN scratch storage. CPU checks run eager PyTorch, never CUDA graphs."""

import argparse
import asyncio
import json
import random
import sys
from dataclasses import asdict
from statistics import median
from time import monotonic
from types import SimpleNamespace

import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.frontend.tokenizer import Tokenizer
from engine.loader.safetensors import load_qwen3_8
from engine.models.decode_graphs import DecodeGraphs, _Block
from tools.common.config import load_config, model_config
from tools.dynamic_graphs import Arrival, trial
from tools.golden.prompts import PROMPTS
from tools.layerdiff.diff import encode_prompt


class _EagerBlock(_Block):
    """CPU reference: execute the same layers between scratch copy-in and copy-out."""

    def _capture(self, run, stream):
        def compute():
            self.output = run()

        self.graph = SimpleNamespace(replay=compute)


class EagerCheck(DecodeGraphs):
    def run(self, layers, x, segments, cos, sin, cache, ops):
        if x.device.type != "cpu":
            raise ValueError("CPU only")
        n = len(segments)
        if n not in self.plans:
            self.plans[n] = self._build(layers, x, cache, ops, None, _EagerBlock)
        return self._execute(x, segments, cos, sin, cache, ops)


def state_bytes(graphs):
    """Count actual unique GDN staging tensors only, excluding graph pools and live KV."""
    if graphs is None:
        return 0
    tensors = {
        id(t): t
        for plan in graphs.plans.values()
        for block in plan
        if isinstance(block, _Block)
        for s in block.states.values()
        for t in (s.conv, s.recurrent)
    }
    return sum(t.nbytes for t in tensors.values())


def load_case(config, device):
    cfg = model_config(load_config(config), "qwen3_5_0_8b")
    tok = Tokenizer(cfg["path"])
    prompts = {
        p.id: ids
        for p in PROMPTS
        if len(ids := encode_prompt(tok, p, cfg["golden"]["thinking"])) <= 1024
    }
    if len(prompts) != 18:
        raise ValueError("expected 18 M2 inputs")
    model, _ = load_qwen3_8(
        cfg["path"],
        torch.bfloat16,
        device,
        request_local=True,
        hf_conv=device == "cuda",
        decode_graphs=(2, 8) if device == "cuda" else (),
    )
    model.decode_graphs = None
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=552,
            scheduler=SchedulerConfig(
                max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=1104
            ),
        ),
    )
    return tok, prompts, engine


def check(engine, prompts, truth):
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
    seqs = engine.generate(list(prompts.values()), params)
    engine.cache.check_idle()
    for name, s in zip(prompts, seqs, strict=True):
        if (
            s.error
            or s.finish_reason != "length"
            or len(s.output_ids) != 64
            or s.output_ids != truth[name]
        ):
            raise RuntimeError(f"{name} failed full greedy check") from s.error
    graphs = engine.model.decode_graphs
    if graphs and set(graphs.plans) != set(graphs.sizes):
        raise RuntimeError("full check did not exercise every selected size")
    return dict(
        matched=len(seqs),
        tokens=sum(len(s.output_ids) for s in seqs),
        state_bytes=state_bytes(graphs),
        replays=graphs.replays if graphs else 0,
    )


POLICIES = {
    "off": ((), False),
    "separate": ((2, 8), False),
    "two": ((2,), True),
    "eight": ((8,), True),
    "both": ((2, 8), True),
}


def workload(names, profile):
    """Independent of M4-E: shuffle inputs, output lengths and arrival intervals."""
    if len(names) != 18:
        raise ValueError("expected 18 prompts")
    names = list(names)
    rng = random.Random(4070)
    rng.shuffle(names)
    lengths = [6, 8, 10, 12, 9, 7] * 3
    rng.shuffle(lengths)
    if profile == "burst":
        offsets = [0] * 6 + [180] * 4 + [540] * 5 + [1250] * 3
    elif profile == "paced":
        offsets = [0]
        for _ in range(17):
            offsets.append(offsets[-1] + rng.randint(260, 470))
    else:
        raise ValueError(profile)
    return [Arrival(*fields) for fields in zip(names, offsets, lengths, strict=True)]


def summarize(runs, checks):
    report = {}
    for name, rows in runs.items():
        if checks[name]["matched"] != 18 or checks[name]["tokens"] != 1152:
            raise RuntimeError("missing full greedy acceptance")
        if len(rows) != 4 or any(r["captures"] or r["net_bytes"] != 0 for r in rows):
            raise RuntimeError("expected four warm runs with stable allocation")
        report[name] = {
            key: median(r[key] for r in rows)
            for key in ("seconds", "useful_tps", "ttft_p95_ms", "latency_p95_ms")
        }
        report[name].update(
            replays=sum(r["replays"] for r in rows),
            decode_steps=sum(sum(r["decode"].values()) for r in rows),
            peak_above_base_bytes=checks[name]["resident_bytes"]
            + max(r["peak_extra_bytes"] for r in rows),
        )
    return report


def frontier(summary, checks):
    """Fastest warm median available as the resident allocation budget grows."""
    best = float("inf")
    choices = []
    for name in sorted(summary, key=lambda k: (checks[k]["resident_bytes"], summary[k]["seconds"])):
        if summary[name]["seconds"] < best:
            best = summary[name]["seconds"]
            choices.append(name)
    return choices


def benchmark(engine, tok, prompts, truth):
    # Load weights once. Each plan owns its scratch; measure its incremental
    # allocation as it is created, then interleave already-warm plans.
    plans = {}
    checks = {}
    for name, (sizes, shared) in POLICIES.items():
        graphs = DecodeGraphs(sizes, shared_state=shared) if sizes else None
        engine.model.decode_graphs = plans[name] = graphs
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = monotonic()
        row = check(engine, prompts, truth)
        torch.cuda.synchronize()
        row.update(
            full_seconds=monotonic() - start,
            resident_bytes=torch.cuda.memory_allocated() - base,
            full_peak_extra_bytes=torch.cuda.max_memory_allocated() - base,
        )
        checks[name] = row
        print(name, row, file=sys.stderr, flush=True)
    profiles = {}
    for profile in ("burst", "paced"):
        jobs = workload(prompts, profile)
        runs = {name: [] for name in plans}
        names = list(plans)
        rotated = names[2:] + names[:2]
        for order in (names, names[::-1], rotated, rotated[::-1]):
            for name in order:
                engine.model.decode_graphs = plans[name]
                row = asyncio.run(asyncio.wait_for(trial(engine, jobs, prompts, truth, tok), 300))
                runs[name].append(row)
                print(
                    profile,
                    name,
                    round(row["seconds"], 3),
                    row["replays"],
                    file=sys.stderr,
                    flush=True,
                )
        summary = summarize(runs, checks)
        profiles[profile] = dict(
            arrivals=[asdict(j) for j in jobs],
            runs=runs,
            summary=summary,
            frontier=frontier(summary, checks),
        )
    return dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        policies=POLICIES,
        checks=checks,
        profiles=profiles,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proxy.qwen3_5_0_8b.toml")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    device = "cpu" if args.cpu_check else "cuda"
    tok, prompts, engine = load_case(args.config, device)
    truth = {k: greedy(engine.model, p, 64, stop_at_eos=False) for k, p in prompts.items()}
    print("solo complete", file=sys.stderr, flush=True)
    if args.cpu_check:
        results = {}
        for label in ("both", "two", "eight", "separate"):
            sizes, shared = POLICIES[label]
            engine.model.decode_graphs = EagerCheck(sizes, shared_state=shared)
            results[label] = check(engine, prompts, truth)
            print(label, results[label], file=sys.stderr, flush=True)
        print(json.dumps(dict(device="cpu", torch=torch.__version__, checks=results)))
    else:
        print(json.dumps(benchmark(engine, tok, prompts, truth)))


if __name__ == "__main__":
    main()
