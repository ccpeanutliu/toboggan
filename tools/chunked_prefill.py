"""M4-I: compare greedy output and the next decode behind a long prefill on sm89."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from engine.core.engine import LLMEngine
from engine.core.greedy import greedy
from engine.core.sequence import SamplingParams
from engine.models.decode_graphs import DecodeGraphs
from engine.server.__main__ import load_serving_model
from tools.common.config import load_config, model_config
from tools.graph_budget import load_case


def run(model, config, prompts, truth):
    engine = LLMEngine(model, config)
    p = SamplingParams(temperature=0, ignore_eos=True, max_tokens=64)
    before = model.decode_graphs.replays if model.decode_graphs else 0
    seqs = engine.generate(list(prompts.values()), p)
    engine.cache.check_idle()
    mismatches = [
        k
        for k, s in zip(prompts, seqs, strict=True)
        if s.error or s.finish_reason != "length" or s.output_ids != truth[k]
    ]
    return dict(
        steps=engine.num_steps,
        mismatches=mismatches,
        matched=len(seqs) - len(mismatches),
        preemptions=engine.scheduler.num_preemptions,
        replays=model.decode_graphs.replays - before if model.decode_graphs else 0,
    )


def gap(model, config, prompts, truth):
    engine = LLMEngine(model, config)
    short = min(prompts, key=lambda k: len(prompts[k]))
    long = max(prompts, key=lambda k: len(prompts[k]))
    p = SamplingParams(temperature=0, ignore_eos=True, max_tokens=2)
    a = engine.add_request(prompts[short], p)
    engine.step()
    b = engine.add_request(prompts[long], p)
    torch.cuda.synchronize()
    start = monotonic()
    while not a.finished:
        engine.step()
    torch.cuda.synchronize()
    seconds = monotonic() - start
    consumed = b.num_computed
    while engine.has_unfinished():
        engine.step()
    engine.cache.check_idle()
    for seq, key in [(a, short), (b, long)]:
        if seq.finish_reason != "length" or seq.output_ids != truth[key][:2]:
            raise RuntimeError(f"{key}: short comparison failed")
    return dict(seconds=seconds, consumed=consumed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/proxy.qwen3_5_0_8b.toml")
    ap.add_argument("--gate", type=Path, help="same model and device, from tools.graph_startup")
    ap.add_argument("--profile", choices=("graphs", "accelerated"), default="graphs")
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    _, prompts, base = load_case(args.config, "cuda")
    model, config = base.model, base.config
    del base
    if args.gate:
        gate = json.loads(args.gate.read_text())
        if (
            gate["prompts"] != prompts
            or gate["device"] != torch.cuda.get_device_name()
            or gate["torch"] != torch.__version__
        ):
            raise ValueError("different inputs or runtime")
        truth = gate["truth"]
    else:
        truth = {k: greedy(model, ids, 64, stop_at_eos=False) for k, ids in prompts.items()}
    if (
        not all(len(truth[k]) == 64 for k in prompts)
        or max(map(len, prompts.values())) <= args.size
    ):
        raise ValueError("need 64-token references and a prompt exceeding the chunk size")
    if args.profile == "accelerated":
        del model
        path = model_config(load_config(args.config), "qwen3_5_0_8b")["path"]
        model, _ = load_serving_model(path, torch.bfloat16, "cuda", args.profile)
    else:
        model.decode_graphs = DecodeGraphs((2, 8), shared_state=True)
    configs = {
        flag: replace(
            config,
            scheduler=replace(
                config.scheduler, chunked_prefill=flag, max_num_batched_tokens=args.size
            ),
        )
        for flag in [False, True]
    }
    report = run(model, configs[True], prompts, truth)
    print(json.dumps(report), flush=True)
    if report["mismatches"]:
        raise SystemExit(1)
    samples = {flag: [] for flag in configs}
    for flag in configs:
        gap(model, configs[flag], prompts, truth)
    for flag in (False, True, True, False, True, False, False, True):
        samples[flag].append(gap(model, configs[flag], prompts, truth))
    print(
        json.dumps(
            dict(
                size=args.size,
                samples=samples,
                median_s={
                    flag: median(x["seconds"] for x in rows) for flag, rows in samples.items()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
