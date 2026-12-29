"""離線單請求診斷共用的參數、引擎設定、正確性檢查與計時邊界。"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}
BLOCK_SIZE = 16


def _bounded_int(low: int, high: int) -> Callable[[str], int]:
    """建立整數區間驗證器，供 argparse 在載入模型前拒絕無效參數。"""

    def _parse(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"必須是整數，收到 {value!r}") from exc
        if not (low <= parsed <= high):
            raise argparse.ArgumentTypeError(f"數值必須介於 {low} 與 {high} 之間，收到 {parsed}")
        return parsed

    return _parse


def parse_args(
    argv: list[str] | None, prog: str | argparse.ArgumentParser, *, default_repeats: int = 3
) -> argparse.Namespace:
    """解析並驗證 CLI 參數；遇到無效參數或不可用的 CUDA 時直接以 argparse 錯誤結束。"""
    ap = argparse.ArgumentParser(prog=prog) if isinstance(prog, str) else prog
    ap.add_argument("--model-dir", required=True, help="本機模型目錄路徑")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--dtype", default="fp32", choices=tuple(DTYPES))
    ap.add_argument("--prompt-tokens", type=_bounded_int(1, 2048), default=16)
    ap.add_argument("--max-tokens", type=_bounded_int(1, 128), default=4)
    ap.add_argument("--seed", type=_bounded_int(0, 2147483647), default=23)
    ap.add_argument("--warmup", type=_bounded_int(0, 50), default=1)
    ap.add_argument("--repeats", type=_bounded_int(1, 100), default=default_repeats)
    args = ap.parse_args(argv)

    if not Path(args.model_dir).is_dir():
        ap.error("--model-dir 必須是存在的本機目錄")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("指定了 --device cuda，但目前 CUDA 不可用（不自動退回 CPU）")
    return args


def fixed_prompt(tok, prompt_tokens: int) -> tuple[str, list[int]]:
    """HTTP 和逐步診斷使用相同文字與 token ID。"""
    text = " a" * prompt_tokens
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != prompt_tokens:
        raise RuntimeError("本機 tokenizer 無法將固定文字分成指定的 token 數")
    return text, ids


def build_engine(args: argparse.Namespace):
    from engine.core.engine import EngineConfig, LLMEngine
    from engine.core.scheduler import SchedulerConfig
    from engine.loader.safetensors import load_qwen3_8

    model, _ = load_qwen3_8(str(args.model_dir), DTYPES[args.dtype], args.device)
    max_len = args.prompt_tokens + args.max_tokens + 1
    num_kv_blocks = (max_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    return LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=num_kv_blocks,
            block_size=BLOCK_SIZE,
            scheduler=SchedulerConfig(
                max_num_seqs=1,
                max_num_batched_tokens=max_len,
                max_model_len=max_len,
            ),
            seed=args.seed,
        ),
    )


def sampling_modes(args: argparse.Namespace):
    from engine.core.sequence import SamplingParams

    return (
        (
            "greedy",
            SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens,
                ignore_eos=True,
            ),
        ),
        (
            "sample",
            SamplingParams(
                temperature=1.0,
                max_tokens=args.max_tokens,
                ignore_eos=True,
                seed=args.seed,
            ),
        ),
    )


def validate_run(
    engine: Any,
    seqs: list[Any],
    mode: str,
    max_tokens: int,
    expected_ids: list[int] | None,
) -> list[int]:
    """驗證單次 generate() 結果、輸出一致性與 KV/GDN cache 閒置狀態。"""
    if len(seqs) != 1:
        raise RuntimeError(f"{mode} 預期回傳 1 條 sequence，實際為 {len(seqs)}")
    seq = seqs[0]
    if seq.error is not None:
        raise RuntimeError(f"{mode} 生成發生錯誤：{seq.error!r}") from seq.error
    if seq.finish_reason != "length":
        raise RuntimeError(f"{mode} finish_reason 預期為 'length'，實際為 {seq.finish_reason!r}")
    if len(seq.output_ids) != max_tokens:
        raise RuntimeError(f"{mode} 輸出 token 數預期為 {max_tokens}，實際為 {len(seq.output_ids)}")
    try:
        engine.cache.check_idle()
    except Exception as exc:
        raise RuntimeError(f"{mode} 結束後 cache 未回到閒置狀態：{exc}") from exc

    output_ids = list(seq.output_ids)
    if expected_ids is not None and output_ids != expected_ids:
        raise RuntimeError(f"{mode} 不同次執行的輸出 token IDs 不一致")
    return output_ids


def measure_direct(
    engine, prompt_ids: list[int], mode: str, params, *, warmup: int, repeats: int, is_cuda: bool
) -> tuple[list[int], list[int]]:
    """直接呼叫 generate，僅計時生成與 CUDA 同步，回傳樣本與核對用的 token。"""
    max_tokens = params.max_tokens
    expected_ids: list[int] | None = None

    for _ in range(warmup):
        seqs = engine.generate([prompt_ids], params)
        expected_ids = validate_run(engine, seqs, mode, max_tokens, expected_ids)

    samples_ns: list[int] = []
    for _ in range(repeats):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        seqs = engine.generate([prompt_ids], params)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed_ns = time.perf_counter_ns() - t0
        expected_ids = validate_run(engine, seqs, mode, max_tokens, expected_ids)
        samples_ns.append(elapsed_ns)

    assert expected_ids is not None
    return samples_ns, expected_ids
