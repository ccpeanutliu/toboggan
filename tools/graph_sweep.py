"""M4-G: fixed-length HTTP arrivals, comparing warmed shared and private GDN buffers.

Run offline on sm89 with python -m tools.graph_sweep. stdout is JSON Lines:
a full correctness gate, individual measured runs, and a final summary on success.
"""

import argparse
import asyncio
import json
import random
import sys
from itertools import product
from statistics import median

import torch

from engine.core.greedy import greedy
from engine.models.decode_graphs import DecodeGraphs
from tools.dynamic_graphs import Arrival, trial
from tools.graph_budget import check, load_case

GAPS = (0, 150, 450)
LENGTHS = (4, 12, 32)
MODES = ("off", "separate", "shared")
SEED = 4071


def arrivals(prompts, gap, length):
    """Hold prompt order constant across the grid, change only the two axes."""
    names = list(prompts)
    if len(names) != 18 or len(set(names)) != 18:
        raise ValueError("expected 18 distinct M2 prompt names")
    if gap not in GAPS or length not in LENGTHS:
        raise ValueError("unknown sweep cell")
    random.Random(SEED).shuffle(names)
    return [Arrival(name, i * gap, length) for i, name in enumerate(names)]


def schedule():
    cells = list(product(GAPS, LENGTHS))
    random.Random(SEED).shuffle(cells)
    for i, (gap, length) in enumerate(cells):
        for rep in range(3):
            # Each mode runs first, second and last once per cell.
            offset = (rep + i) % 3
            for mode in MODES[offset:] + MODES[:offset]:
                yield gap, length, rep, mode


def validate(row, jobs, mode):
    """trial() has already checked the generated IDs, finish reasons and cache."""
    if row["captures"] or row["net_bytes"] != 0 or row["preemptions"]:
        raise RuntimeError("unexpected capture, change in allocation or preemption")
    if len(row["requests"]) != 18:
        raise RuntimeError("incomplete run")
    for request, job in zip(row["requests"], jobs, strict=True):
        if (request["name"], request["tokens"], request["reason"]) != (
            job.name,
            job.length,
            "length",
        ):
            raise RuntimeError("unexpected HTTP result")
    # Every client gets one token from prefill, then exactly length-1 from decode.
    if sum(int(n) * count for n, count in row["decode"].items()) != sum(j.length - 1 for j in jobs):
        raise RuntimeError("decode work mismatch")
    expected = sum(count for n, count in row["decode"].items() if int(n) in (2, 8))
    if row["replays"] != (0 if mode == "off" else expected):
        raise RuntimeError("replay count mismatch")


def summarize(rows, checks):
    if any((checks[m]["matched"], checks[m]["tokens"]) != (18, 1152) for m in MODES):
        raise RuntimeError("full correctness gate failed")
    if [(r["gap_ms"], r["length"], r["rep"], r["mode"]) for r in rows] != list(schedule()):
        raise RuntimeError("missing, duplicate or out-of-order runs")
    cells = []
    for gap, length in product(GAPS, LENGTHS):
        cell = {"gap_ms": gap, "length": length}
        for mode in MODES:
            runs = [r for r in rows if (r["gap_ms"], r["length"], r["mode"]) == (gap, length, mode)]
            metrics = {
                k: median(r[k] for r in runs)
                for k in ("seconds", "useful_tps", "ttft_p95_ms", "latency_p95_ms")
            }
            metrics.update(
                min_s=min(r["seconds"] for r in runs),
                max_s=max(r["seconds"] for r in runs),
                replays=sum(r["replays"] for r in runs),
                decode_steps=sum(sum(r["decode"].values()) for r in runs),
                peak_above_base_bytes=checks[mode]["resident_bytes"]
                + max(r["peak_extra_bytes"] for r in runs),
            )
            cell[mode] = metrics
        cell["saving_pct"] = 100 * (1 - cell["shared"]["seconds"] / cell["off"]["seconds"])
        cell["vs_separate_pct"] = 100 * (
            1 - cell["shared"]["seconds"] / cell["separate"]["seconds"]
        )
        cells.append(cell)
    return cells


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proxy.qwen3_5_0_8b.toml")
    args = parser.parse_args()
    tok, prompts, engine = load_case(args.config, "cuda")
    truth = {k: greedy(engine.model, ids, 64, stop_at_eos=False) for k, ids in prompts.items()}
    plans = {
        "off": None,
        "separate": DecodeGraphs((2, 8)),
        "shared": DecodeGraphs((2, 8), shared_state=True),
    }
    checks = {}
    for mode, graphs in plans.items():
        engine.model.decode_graphs = graphs
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        checks[mode] = check(engine, prompts, truth)
        torch.cuda.synchronize()
        checks[mode]["resident_bytes"] = torch.cuda.memory_allocated() - base
        print(mode, checks[mode], file=sys.stderr, flush=True)
    emit(
        "gate",
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        checks=checks,
        seed=SEED,
        order=[j.name for j in arrivals(prompts, 0, LENGTHS[0])],
    )
    rows = []
    for gap, length, rep, mode in schedule():
        jobs = arrivals(prompts, gap, length)
        engine.model.decode_graphs = plans[mode]
        row = asyncio.run(asyncio.wait_for(trial(engine, jobs, prompts, truth, tok), 300))
        validate(row, jobs, mode)
        row.update(gap_ms=gap, length=length, rep=rep, mode=mode)
        rows.append(row)
        emit("run", **row)
        print(
            len(rows),
            gap,
            length,
            rep,
            mode,
            round(row["seconds"], 3),
            row["replays"],
            file=sys.stderr,
            flush=True,
        )
    emit("summary", cells=summarize(rows, checks))


if __name__ == "__main__":
    main()
