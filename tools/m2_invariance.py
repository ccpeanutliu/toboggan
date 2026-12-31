"""M2 驗收的真實權重版：混合長度的 prompt 一起跑，greedy 輸出要和逐條單獨跑相同。

    uv run python -m tools.m2_invariance --config <toml> --model <name> --dtype fp32|bf16 [--device cuda] [--max-tokens 64]

prompt 用 tools.golden 的 20 個固定 prompt（照 config 的 thinking 設定套 chat template）。
單獨跑用 M1 的 greedy（連續 cache）；一起跑用 LLMEngine（paged cache、scheduler、sampler）。
結果寫到 <work_dir>/m2/invariance-<model>-<dtype>.json。結束碼：0 全部相同；1 有不同。
加 --request-local 時只改投影和正規化的分組。加 --decode-graphs 2 8 時只重播
這兩種批次大小的多請求 GDN 解碼。計時含首次建圖，選用模式的報告有獨立後綴。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main(argv: list[str] | None = None) -> int:
    import torch

    from engine.core.engine import EngineConfig, LLMEngine
    from engine.core.greedy import greedy
    from engine.core.scheduler import SchedulerConfig
    from engine.core.sequence import SamplingParams
    from engine.frontend.tokenizer import Tokenizer
    from engine.loader.safetensors import load_qwen3_8
    from tools.common.config import load_config, model_config
    from tools.golden.prompts import PROMPTS
    from tools.layerdiff.diff import DTYPES, encode_prompt

    ap = argparse.ArgumentParser(prog="python -m tools.m2_invariance")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    ap.add_argument("--device", default="cpu", help="例如 cuda")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024, help="比這長的 prompt 不用")
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument(
        "--request-local", action="store_true", help="M4-C 實驗：依請求切分投影和正規化"
    )
    ap.add_argument("--hf-conv", action="store_true", help="M4-C 實驗：sm89 BF16 用 HF 分組卷積")
    ap.add_argument(
        "--decode-graphs",
        type=int,
        nargs="+",
        default=[],
        help="M4-D 重播 GDN 解碼的批次大小，需要 --request-local",
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    mcfg = model_config(cfg, args.model)
    model, _ = load_qwen3_8(
        mcfg["path"],
        DTYPES[args.dtype],
        args.device,
        request_local=args.request_local,
        hf_conv=args.hf_conv,
        decode_graphs=tuple(args.decode_graphs),
    )
    golden = mcfg.get("golden", {})
    tok = Tokenizer(golden.get("tokenizer_path") or mcfg["path"])
    thinking = golden.get("thinking", {})
    ids, skipped = {}, {}
    for p in PROMPTS:
        x = encode_prompt(tok, p, thinking)  # 與 layerdiff 的 frontend 檢查同一套編碼
        if len(x) <= args.max_prompt_tokens:
            ids[p.id] = x
        else:
            skipped[p.id] = len(x)
    n = args.max_tokens
    t0 = time.time()
    alone = {pid: greedy(model, x, n, stop_at_eos=False) for pid, x in ids.items()}
    t_alone = time.time() - t0
    max_len = max(len(x) for x in ids.values()) + n + 1
    bs = args.block_size
    eng = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=-(-max_len // bs) * args.max_num_seqs,
            block_size=bs,
            scheduler=SchedulerConfig(
                max_num_seqs=args.max_num_seqs, max_num_batched_tokens=4096, max_model_len=max_len
            ),
        ),
    )
    t0 = time.time()
    seqs = eng.generate(
        list(ids.values()), SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
    )
    t_batch = time.time() - t0
    eng.cache.check_idle()
    results = []
    for (pid, x), s in zip(ids.items(), seqs, strict=True):
        a = alone[pid]
        b = s.output_ids
        first = next((i for i, (u, v) in enumerate(zip(a, b, strict=False)) if u != v), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        results.append(
            {
                "prompt": pid,
                "prompt_tokens": len(x),
                "alone_tokens": len(a),
                "batch_tokens": len(b),
                "first_diff": first,
                "finish_reason": s.finish_reason,
                "error": None if s.error is None else repr(s.error),
            }
        )
        print(
            f"[m2] {pid:<22} tokens {len(x):>5}  {'相同' if first is None else f'第 {first} 個不同'}"
        )
    same = sum(r["first_diff"] is None for r in results)
    report = {
        "model": args.model,
        "dtype": args.dtype,
        "device": args.device,
        "torch": torch.__version__,
        "max_tokens": n,
        "max_num_seqs": args.max_num_seqs,
        "block_size": bs,
        "steps": eng.num_steps,
        "preemptions": eng.scheduler.num_preemptions,
        "request_local": args.request_local,
        "hf_conv": args.hf_conv,
        "decode_graphs": args.decode_graphs,
        "graph_steps": model.decode_graphs.replays if model.decode_graphs else 0,
        "seconds_alone": round(t_alone, 1),
        "seconds_batched": round(t_batch, 1),
        "same": same,
        "skipped_prompts": skipped,
        "results": results,
    }
    suffix = "-request-local" if args.request_local else ""
    if args.hf_conv:
        suffix += "-hf-conv"
    if args.decode_graphs:
        suffix += "-graphs-" + "-".join(map(str, args.decode_graphs))
    out = Path(cfg["run"]["work_dir"]) / "m2" / f"invariance-{args.model}-{args.dtype}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if skipped:
        print(f"[m2] 超過 --max-prompt-tokens 沒有比對：{skipped}")
    if args.decode_graphs:
        print(f"[m2] CUDA graph 重播 {report['graph_steps']} 步，混批計時含首次建圖")
    print(f"[m2] {same}/{len(results)} 相同；單獨 {t_alone:.0f}s、一起 {t_batch:.0f}s；報告：{out}")
    return 0 if same == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
