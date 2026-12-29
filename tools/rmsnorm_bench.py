"""M4-A。固定同一台引擎與輸入，交替執行 PyTorch 和融合 RMSNorm。"""

import argparse
import json
from statistics import median
from unittest.mock import patch

import torch

from engine.frontend.tokenizer import Tokenizer
from engine.kernels.registry import REFERENCE, TRITON_RMS_NORM, resolve
from tools.common.single_request import build_engine, fixed_prompt, parse_args, sampling_modes
from tools.phase_profile import _measure


def _compare(engine, ids, params, args, kernels):
    # 所有 layer 共用同一個 K。只替換 rms_norm，兩邊都以同一份 reference token 驗證。
    table = engine.model.K
    samples = {name: [] for name in kernels}
    expected = None
    order = list(kernels)
    for i in range(-args.warmup, args.repeats):
        pair = order if i < 0 or i % 2 == 0 else order[::-1]
        for name in pair:
            with patch.object(table, "rms_norm", kernels[name]):
                expected, sample = _measure(engine, ids, params, args.mode, expected, True)
            if i >= 0:
                samples[name].append(sample)

    return {
        name: {
            "prefill_ms": median(s["prefill_step_ms"] for s in runs),
            "decode_ms": median(sum(s["decode_steps_ms"]) for s in runs),
            "samples": runs,
        }
        for name, runs in samples.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.rmsnorm_bench")
    parser.add_argument("--mode", choices=("greedy", "sample"), required=True)
    args = parse_args(argv, parser, default_repeats=10)
    if args.device != "cuda" or args.dtype != "bf16":
        parser.error("融合實驗需要 --device cuda --dtype bf16")
    if args.max_tokens < 2 or args.warmup < 1:
        parser.error("至少需要一次暖身與兩個輸出 token")
    if args.repeats % 2:
        parser.error("請指定偶數 --repeats，例如 --repeats 10，讓兩種執行順序次數相同")
    engine = build_engine(args)
    arch = engine.model.K.arch
    candidate = resolve(arch, prefer=(TRITON_RMS_NORM, REFERENCE))
    if candidate.chosen["rms_norm"] != TRITON_RMS_NORM or engine.model.cfg.hidden_size != 1024:
        parser.error("需要 sm89、Triton 及 hidden_size=1024，拒絕用回退路徑計時")
    kernels = {
        REFERENCE: resolve(arch, prefer=(REFERENCE,)).rms_norm,
        TRITON_RMS_NORM: candidate.rms_norm,
    }
    _, ids = fixed_prompt(Tokenizer(args.model_dir), args.prompt_tokens)
    params = dict(sampling_modes(args))[args.mode]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "args": {k: v for k, v in vars(args).items() if k != "model_dir"},
        "results": _compare(engine, ids, params, args, kernels),
    }
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
