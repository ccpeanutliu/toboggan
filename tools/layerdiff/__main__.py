"""python -m tools.layerdiff --config <toml> --model <name> --dtype fp32|bf16

讀 tools.golden 產生的 golden，載入 engine，逐層比對。結果寫到
<work_dir>/layerdiff/<model>/<dtype>/report-<UTC 時間>.json，並在終端機印出摘要。

沒有指定 --prompts 時，golden 必須有全部 20 個 prompt 而且狀態都是 ok，否則算沒通過
（加 --allow-partial 時只列出缺少的，不算失敗）。

結束碼：0 全部通過；1 有 prompt 沒通過或 golden 不完整；2 設定、載入或結構錯誤（golden 與這次比對對不上、
程式例外）。出現 2 時，能寫的報告仍然會寫出來。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tools.common.config import ConfigError, load_config, model_config  # noqa: E402
from tools.layerdiff.diff import DEFAULT_TOL, DTYPES, diff_prompt, scan_golden  # noqa: E402


def _summary(r: dict) -> str:
    if "error" in r:
        return f"[layerdiff] {r['prompt']:<22} 錯誤  {r['error']}"
    g = r.get("greedy")
    greedy = (
        "略過"
        if g is None
        else {"match": "一致", "near_tie": f"第 {g['first_diff']} 個同分分歧"}.get(
            g["status"], f"第 {g['first_diff']} 個不同"
        )
    )
    fe = r.get("frontend")
    frontend = "-" if fe is None else ("一致" if fe["match"] else f"第 {fe['first_diff']} 個不同")
    return (
        f"[layerdiff] {r['prompt']:<22} {'通過' if r['ok'] else '未通過'}  tokens {r['n_tokens']:>5}  "
        f"層誤差 {r['max_layer_rel_err']:.2e}  逐位置 {r['max_position_rel_err']:.2e}  "
        f"logits {r['logits_last_rel_err']:.2e}  第一個超標 {r['first_layer_over_tol'] or '-'}  "
        f"top-1 不同 {len(r['top1_mismatch_positions'])}（同分 {len(r['top1_near_tie_positions'])}）  "
        f"greedy {greedy}  frontend {frontend}  {r['seconds']}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.layerdiff")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    parser.add_argument("--golden", help="golden 目錄，預設 <work_dir>/golden/<model>/<dtype>")
    parser.add_argument("--prompts", help="只比這些 prompt id（逗號分隔），預設全部 20 個")
    parser.add_argument("--allow-partial", action="store_true", help="golden 缺 prompt 時不算失敗")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tol", type=float, help="整體相對誤差的上限")
    parser.add_argument("--tol-position", type=float, help="逐位置相對誤差最大值的上限")
    parser.add_argument("--tie-margin", type=float, help="logits 差距在這以內視為同分")
    parser.add_argument("--no-greedy", action="store_true", help="不跑 greedy 比對")
    parser.add_argument(
        "--no-frontend", action="store_true", help="不檢查 tokenizer 與 chat template"
    )
    parser.add_argument("--out", help="報告路徑")
    parser.add_argument(
        "--request-local", action="store_true", help="M4-C 實驗：依請求切分投影和正規化"
    )
    parser.add_argument(
        "--hf-conv", action="store_true", help="M4-C 實驗：sm89 BF16 用 HF 分組卷積"
    )
    parser.add_argument("--profile", choices=("local", "graphs", "accelerated"))
    args = parser.parse_args(argv)
    if args.profile and (args.request_local or args.hf_conv):
        parser.error("--profile already includes --request-local and --hf-conv")

    try:
        from tools.golden.prompts import PROMPTS

        cfg = load_config(args.config)
        mcfg = model_config(cfg, args.model)
        work = Path(cfg["run"]["work_dir"])
        golden_dir = Path(args.golden) if args.golden else work / "golden" / args.model / args.dtype
        by_id = {p.id: p for p in PROMPTS}
        expected = [p for p in (args.prompts or "").split(",") if p] or list(by_id)
        prompts, missing = scan_golden(golden_dir, expected)
        if args.prompts and missing:
            raise FileNotFoundError(f"指定的 prompt 沒有可用的 golden：{missing}")
        if not prompts:
            raise FileNotFoundError(f"{golden_dir} 裡沒有可比對的 golden")

        import torch

        from engine.loader.safetensors import load_qwen3_8

        started = time.time()
        if args.profile:
            from engine.server.__main__ import load_serving_model

            model, load_report = load_serving_model(
                mcfg["path"], DTYPES[args.dtype], args.device, args.profile
            )
        else:
            model, load_report = load_qwen3_8(
                mcfg["path"],
                DTYPES[args.dtype],
                args.device,
                request_local=args.request_local,
                hf_conv=args.hf_conv,
            )
        load_seconds = round(time.time() - started, 2)
        tokenizer = thinking = None
        if not args.no_frontend:
            from engine.frontend.tokenizer import Tokenizer

            golden_cfg = mcfg.get("golden", {})
            tokenizer = Tokenizer(golden_cfg.get("tokenizer_path") or mcfg["path"])
            thinking = golden_cfg.get("thinking", {})
    except (ConfigError, FileNotFoundError, KeyError, OSError, ValueError, RuntimeError) as exc:
        print(f"[layerdiff] 錯誤：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    tol = DEFAULT_TOL[args.dtype]
    tol = replace(
        tol,
        layer=args.tol if args.tol is not None else tol.layer,
        position=args.tol_position if args.tol_position is not None else tol.position,
        tie_margin=args.tie_margin if args.tie_margin is not None else tol.tie_margin,
    )
    print(
        f"[layerdiff] {args.model} {args.dtype}：比對 {len(prompts)} 個 prompt，缺 {len(missing)} 個；"
        f"容忍值 {tol}；kernel {model.K.chosen}",
        flush=True,
    )
    for pid, reason in missing.items():
        print(f"[layerdiff] {pid:<22} 缺少  {reason}", flush=True)

    results = []
    errors = 0
    for pid in prompts:
        frontend = None
        if tokenizer is not None and pid in by_id:
            frontend = (tokenizer, by_id[pid], thinking)
        try:
            r = diff_prompt(
                model,
                golden_dir,
                pid,
                DTYPES[args.dtype],
                tol,
                run_greedy=not args.no_greedy,
                frontend=frontend,
            )
        except Exception as exc:  # 一個 prompt 出錯不影響其他的；最後以結束碼 2 回報
            errors += 1
            r = {
                "prompt": pid,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        results.append(r)
        print(_summary(r), flush=True)

    passed = sum(r["ok"] for r in results)
    incomplete = bool(missing) and not args.allow_partial
    report = {
        "schema": 2,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "model_path": str(mcfg["path"]),
        "dtype": args.dtype,
        "device": args.device,
        "profile": args.profile,
        "request_local": args.request_local or bool(args.profile),
        "hf_conv": args.hf_conv or bool(args.profile),
        "golden_dir": str(golden_dir),
        "tolerance": {"layer": tol.layer, "position": tol.position, "tie_margin": tol.tie_margin},
        "kernels": model.K.chosen,
        "load": {
            "seconds": load_seconds,
            "loaded": load_report.loaded,
            "ignored": load_report.ignored,
        },
        "torch": torch.__version__,
        "expected": expected,
        "missing": missing,
        "allow_partial": args.allow_partial,
        "passed": passed,
        "failed": [r["prompt"] for r in results if not r["ok"]],
        "errors": errors,
        "results": results,
    }
    out = (
        Path(args.out)
        if args.out
        else (
            work
            / "layerdiff"
            / args.model
            / args.dtype
            / f"report-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    tmp.replace(out)
    note = f"，缺 {len(missing)} 個 prompt 的 golden" if missing else ""
    print(f"[layerdiff] {passed}/{len(results)} 通過{note}；報告：{out}")
    if errors:
        return 2
    return 0 if passed == len(results) and not incomplete else 1


if __name__ == "__main__":
    sys.exit(main())
