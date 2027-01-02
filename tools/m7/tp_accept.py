"""Gloo TP 1/2/4 acceptance against standalone unsharded FP32.

python -m tools.m7.tp_accept --muse-golden work/muse-golden
Reuses M6 prompt inventories and length-only greedy generation, with
prefix sharing disabled throughout. No NCCL or real model claims.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from engine.parallel.model import shard_model
from engine.parallel.workers import run_workers
from tests.support.tiny import save_tiny
from tools.m6.accept import (
    CASE_IDS,
    LONG_PROMPT_IDS,
    PARAMS,
    PROMPTS,
    STEPS,
    _alone,
    _digest,
    _engine,
    _first_difference,
    _load,
)


def _orders(name, prompts):
    expected = CASE_IDS if name == "tiny-muse" else tuple(p.id for p in PROMPTS)
    if tuple(prompts) != expected or len(prompts) != 20 or not all(prompts.values()):
        raise ValueError("unexpected input inventory")
    short = tuple(k for k in prompts if k not in LONG_PROMPT_IDS)
    first, second = sorted(LONG_PROMPT_IDS, key=lambda k: len(prompts[k]), reverse=True)
    return {
        "forward": short,
        "reverse": short[::-1],
        "long": (first, "raw_one_word", second, "chat_zh"),
    }


def _sweep(model, prompts, alone, order, concurrency):
    width = min(len(order), concurrency)
    engine, _ = _engine(model, [prompts[k] for k in order], width, None)
    requests = {engine.add_request(prompts[k], PARAMS): k for k in order}
    joint = dict.fromkeys(order, 0)
    peak = 0
    while engine.has_unfinished():
        before = {s: len(s.output_ids) for s in requests}
        engine.step()
        if not engine.last_step_ran or engine.num_steps > len(order) * STEPS:
            raise RuntimeError("stalled TP sweep")
        decoding = {requests[s] for s in engine.last_batch if 0 < before[s] < len(s.output_ids)}
        peak = max(peak, len(decoding))
        if len(decoding) > 1:
            for key in decoding:
                if key not in LONG_PROMPT_IDS or decoding.difference(LONG_PROMPT_IDS):
                    joint[key] += 1
    engine.cache.check_idle()
    cases = {}
    for seq, key in requests.items():
        diff = _first_difference(alone[key], seq.output_ids)
        ok = (
            seq.finished
            and not seq.error
            and seq.finish_reason == "length"
            and len(seq.output_ids) == STEPS
            and seq.prompt_ids == prompts[key]
            and joint[key] > 0
            and diff is None
        )
        cases[key] = dict(
            passed=ok,
            first_diff=diff,
            output_ids=seq.output_ids,
            finish_reason=seq.finish_reason,
            joint_decode_steps=joint[key],
            error=None if seq.error is None else type(seq.error).__name__,
        )
    same = sum(r["passed"] for r in cases.values())
    return dict(
        passed=same == len(order) and peak == width,
        same=same,
        peak_decode_batch=peak,
        idle=True,
        cases=cases,
    )


@torch.inference_mode()
def _worker(rank, size, reference, roots):
    rows = {}
    for name, control in reference.items():
        model, prompts, _ = _load(name, roots[name], "cpu")
        if _digest(prompts) != control["case_set_sha256"]:
            raise ValueError("worker inputs changed")
        shard = shard_model(model)
        orders = _orders(name, prompts)
        rows[name] = {
            str(n): {
                key: _sweep(shard, prompts, control["alone"], order, n)
                for key, order in orders.items()
            }
            for n in (2, 4, 8)
        }
    return rows


def _evaluate(ranks, size):
    if size not in (1, 2, 4) or len(ranks) != size:
        raise ValueError("missing rank reports")
    agree = all(row == ranks[0] for row in ranks)
    rows = ranks[0]
    passed = (
        agree
        and set(rows) == {"tiny-muse", "tiny-qwen"}
        and all(
            set(model) == {"2", "4", "8"}
            and all(
                set(group) == {"forward", "reverse", "long"}
                and all(row["passed"] for row in group.values())
                for group in model.values()
            )
            for model in rows.values()
        )
    )
    return dict(
        passed=passed,
        ranks_agree=agree,
        models=ranks[0],
        disagreements={str(i): r for i, r in enumerate(ranks) if r != ranks[0]},
    )


@torch.inference_mode()
def run(output, muse_golden):
    if muse_golden and output.resolve().is_relative_to(muse_golden.resolve()):
        raise ValueError("write outside the golden directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        passed=False,
        complete=False,
        backend="gloo",
        dtype="float32",
        torch=str(torch.__version__),
        steps=STEPS,
        reference={},
        results={},
        limits="CPU FP32 tiny models. Cache sharing off. No NCCL or release evidence.",
    )

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    if not muse_golden or not muse_golden.is_dir():
        raise ValueError("expected a local Muse golden directory")
    # Save once outside the process group. Distributed save_pretrained can
    # omit config.json on nonzero ranks. All ranks read the same checkpoint.
    with TemporaryDirectory() as tmp:
        roots = {"tiny-muse": muse_golden, "tiny-qwen": save_tiny("qwen3_8", Path(tmp))}
        for name in ("tiny-muse", "tiny-qwen"):
            model, prompts, source = _load(name, roots[name], "cpu")
            _orders(name, prompts)
            report["reference"][name] = dict(
                source=source, case_set_sha256=_digest(prompts), alone=_alone(model, prompts)
            )
        save()
        for size in (1, 2, 4):
            ranks = run_workers(size, _worker, report["reference"], roots, timeout=600)
            report["results"][str(size)] = _evaluate(ranks, size)
            save()
            print(f"TP={size} passed={report['results'][str(size)]['passed']}", flush=True)
    report["passed"] = all(r["passed"] for r in report["results"].values())
    report["complete"] = True
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--muse-golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("work/m7/tp-accept.json"))
    args = parser.parse_args()
    if args.muse_golden and args.output.resolve().is_relative_to(args.muse_golden.resolve()):
        parser.error("write outside the golden directory")
    torch.set_num_threads(1)
    if not run(args.output, args.muse_golden)["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
