"""M4-H: measure lazy creation of shared (2, 8) decode graphs and HTTP payback."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from engine.core.greedy import greedy
from engine.models.decode_graphs import DecodeGraphs
from tools.dynamic_graphs import Arrival, trial
from tools.graph_budget import check, load_case
from tools.graph_sweep import arrivals, emit


def gate(config):
    _, prompts, engine = load_case(config, "cuda")
    truth = {k: greedy(engine.model, ids, 64, stop_at_eos=False) for k, ids in prompts.items()}
    checks = {}
    for mode, graphs in (("off", None), ("shared", DecodeGraphs((2, 8), shared_state=True))):
        engine.model.decode_graphs = graphs
        checks[mode] = check(engine, prompts, truth)
        print(mode, checks[mode], file=sys.stderr, flush=True)
    emit(
        "gate",
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        checks=checks,
        truth=truth,
        prompts=prompts,
    )


# A wave is a simultaneous burst. No new work is sent until it has drained.
# Include a single-request negative control and both shapes in the restart test.
WAVES = {(1, 4): 3, (2, 4): 8, (8, 4): 4, (2, 12): 4, (8, 12): 3}
ONE_STEP = {(2, 2): 6, (8, 2): 5}
RESTART = {(18, 4): 2}
REPS = 3
MODES = ("off", "shared")


class TimedGraphs(DecodeGraphs):
    """Host wall time in the real build path, without injecting GPU fences."""

    def __init__(self):
        super().__init__((2, 8), shared_state=True)
        self.costs = {}

    def _build(self, layers, x, cache, ops, capture):
        start = monotonic()
        plan = super()._build(layers, x, cache, ops, capture)
        self.costs[len(x)] = monotonic() - start
        return plan


def validate(row, jobs, mode, index):
    # trial checks the actual token IDs, SSE, usage, idle cache and replay counts.
    n = len(jobs)
    expected = {1: {1: 1}, 2: {2: 1}, 8: {8: 1}, 18: {8: 2, 2: 1}}[n]
    steps = {size: count * (jobs[0].length - 1) for size, count in expected.items()}
    hits = {k: v for k, v in steps.items() if k in (2, 8) and mode == "shared"}
    if row["preemptions"] or row["decode"] != steps or row["replays"] != sum(hits.values()):
        raise RuntimeError("unexpected scheduling or replay")
    if row["captures"] != (sorted(hits) if index == 0 else []):
        raise RuntimeError("unexpected graph capture")
    if sorted(row["build_s"]) != row["captures"] or (index > 0 and row["net_bytes"]):
        raise RuntimeError("unexpected allocation or missing build timing")
    if [(q["name"], q["tokens"], q["reason"]) for q in row["requests"]] != [
        (job.name, job.length, "length") for job in jobs
    ]:
        raise RuntimeError("unexpected HTTP response")


def measure(case, reference, n, length, index, mode, origin=None):
    tok, prompts, engine = case
    if prompts != reference["prompts"]:
        raise RuntimeError("inputs changed since correctness check")
    # Reuse the M4-G prompt order, including for a single decode after prefill.
    jobs = [Arrival(job.name, 0, length) for job in arrivals(prompts, 0, 4)[:n]]
    graphs = engine.model.decode_graphs
    row = asyncio.run(
        asyncio.wait_for(trial(engine, jobs, prompts, reference["truth"], tok, origin=origin), 300)
    )
    row["build_s"] = graphs.costs.copy() if graphs else {}
    if graphs:
        graphs.costs.clear()
    validate(row, jobs, mode, index)
    texts = [
        q["submit_lag_ms"] + q["first_text_ms"]
        for q in row["requests"]
        if q["first_text_ms"] is not None
    ]
    row.update(first_ms=min(texts, default=None), text_count=len(texts))
    return row


def series(config, reference, mode, origin):
    case = load_case(config, "cuda")
    torch.cuda.synchronize()
    loaded = monotonic() - origin
    case[2].model.decode_graphs = TimedGraphs() if mode == "shared" else None
    n, length = next(iter(RESTART))
    rows = [measure(case, reference, n, length, i, mode, origin) for i in range(RESTART[n, length])]
    first = rows[0]
    offset = first["requests"][0]["start_offset_s"]
    first["process_first_s"] = (
        None if first["first_ms"] is None else offset + first["first_ms"] / 1000
    )
    first["process_done_s"] = offset + first["seconds"]
    emit("process", load_s=loaded, mode=mode, rows=rows)


def schedule(cases):
    for rep in range(REPS):
        for pos, (n, length) in enumerate(cases):
            yield rep, n, length, MODES if (rep + pos) % 2 == 0 else MODES[::-1]


def run_waves(config, reference, cases):
    case = load_case(config, "cuda")
    engine = case[2]
    # Warm the runtime and both batch sizes without retaining any plan.
    measure(case, reference, 18, 4, 0, "off")
    for rep, n, length, order in schedule(cases):
        graphs = TimedGraphs()
        rows = {m: [] for m in MODES}
        for i in range(cases[n, length]):
            for mode in order if i % 2 == 0 else order[::-1]:
                engine.model.decode_graphs = graphs if mode == "shared" else None
                rows[mode].append(measure(case, reference, n, length, i, mode))
        engine.model.decode_graphs = None
        yield dict(rep=rep, n=n, length=length, order=order, rows=rows)


def run_fresh(config, path):
    for rep, n, length, order in schedule(RESTART):
        rows = {}
        loaded = {}
        for mode in order:
            command = [
                sys.executable,
                "-B",
                "-m",
                "tools.graph_startup",
                "--config",
                config,
                "--reference",
                str(path),
                "--process",
                mode,
                "--origin",
                str(monotonic()),
            ]
            result = json.loads(subprocess.check_output(command, timeout=300))
            if result["mode"] != mode:
                raise RuntimeError("wrong process mode")
            rows[mode] = result["rows"]
            loaded[mode] = result["load_s"]
        yield dict(rep=rep, n=n, length=length, order=order, rows=rows, load_s=loaded)


def crossover(deltas, n):
    """First measured boundary with positive cumulative savings through the end."""
    if not deltas or deltas[-1] <= 0:
        return None
    last_loss = max((i for i, v in enumerate(deltas) if v <= 0), default=-1)
    return n * (last_loss + 2)


def summarize(records, cases):
    if [(r["rep"], r["n"], r["length"], tuple(r["order"])) for r in records] != list(
        schedule(cases)
    ):
        raise RuntimeError("incomplete or out-of-order comparison")
    results = []
    for (n, length), count in cases.items():
        pairs = [r["rows"] for r in records if (r["n"], r["length"]) == (n, length)]
        if any(len(p[m]) != count for p in pairs for m in MODES):
            raise RuntimeError("missing wave")
        curves = []
        for p in pairs:
            curve = []
            # In the process experiment charge interpreter, model and server startup
            # once. Subsequent waves only charge the measured HTTP work.
            elapsed = 0
            if "process_done_s" in p["off"][0]:
                elapsed = (
                    p["off"][0]["requests"][0]["start_offset_s"]
                    - p["shared"][0]["requests"][0]["start_offset_s"]
                )
            for a, b in zip(p["off"], p["shared"], strict=True):
                elapsed += a["seconds"] - b["seconds"]
                curve.append(elapsed)
            curves.append(curve)
        savings = [median(values) for values in zip(*curves, strict=True)]
        eligible = n != 1
        results.append(
            dict(
                n=n,
                length=length,
                cumulative_s=savings,
                payback_requests=crossover(savings, n) if eligible else None,
                by_rep=[crossover(c, n) if eligible else None for c in curves],
                build_s=median(sum(p["shared"][0]["build_s"].values()) for p in pairs),
                **{
                    m: dict(
                        first_s=median(p[m][0]["seconds"] for p in pairs),
                        warm_s=median(r["seconds"] for p in pairs for r in p[m][1:]),
                    )
                    for m in MODES
                },
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proxy.qwen3_5_0_8b.toml")
    parser.add_argument("--reference", type=Path, help="JSON from the initial correctness run")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--one-step", action="store_true", help="one decode step after prefill")
    variant.add_argument("--fresh", action="store_true", help="start a new process for each mode")
    parser.add_argument("--process", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--origin", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.reference:
        if args.fresh or args.process or args.one_step:
            parser.error("supply --reference first")
        gate(args.config)
        return
    reference = json.loads(args.reference.read_text())
    if any(
        (c["matched"], c["tokens"]) != (18, 1152) for c in (reference["checks"][m] for m in MODES)
    ):
        raise RuntimeError("failed correctness check")
    if args.process:
        series(args.config, reference, args.process, args.origin)
        return
    cases = RESTART if args.fresh else ONE_STEP if args.one_step else WAVES
    runs = (
        run_fresh(args.config, args.reference)
        if args.fresh
        else run_waves(args.config, reference, cases)
    )
    records = []
    for pair in runs:
        emit("pair", **pair)
        records.append(pair)
        print(
            len(records),
            pair["n"],
            pair["length"],
            pair["rep"],
            *[round(pair["rows"][m][0]["seconds"], 3) for m in MODES],
            file=sys.stderr,
            flush=True,
        )
    emit("summary", cases=summarize(records, cases))


if __name__ == "__main__":
    main()
