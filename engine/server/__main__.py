"""`python -m engine.server --model <path> ...`：啟動 OpenAI 相容 server（M3）。

flag 名稱與意義照 `vllm serve`（計畫第 9 節）。計畫列的子集之外，另外接受幾個跑起來必需、和 vLLM 同名的 flag
（--dtype、--max-num-seqs、--max-num-batched-tokens、--block-size、--num-gpu-blocks-override、
--max-num-queued-reqs、--seed、--generation-config）。其他 flag 在啟動時報錯並列出。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("engine.server")

REASONING_PARSERS = ("qwen3",)
TOOL_PARSERS = ("qwen3_coder", "muse")
CPU_KV_BYTES = 4 << 30  # CPU 上沒有 --gpu-memory-utilization 可用，KV cache 固定用 4 GiB
CUDA_RESERVE_BYTES = 2 << 30  # activation 等的保留量（還沒有 profile，GPU 上未驗證）


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m engine.server", description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="模型目錄（本機路徑；serving 不連 Hub）")
    p.add_argument("--served-model-name", nargs="+", default=None)
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="預設 127.0.0.1。除了 127.0.0.1 和 ::1，都必須設定 TOBOGGAN_API_KEY",
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-model-len", type=_parse_len, default=None)
    p.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)  # vLLM cache.py:186
    p.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="FP32 分段，低精度限完整相同輸入。僅限單一信任範圍，整個服務實例共用，不能跨租戶",
    )
    p.add_argument("--prefix-entries", type=int, default=4, help="最多保留的前綴保存點數，預設 4")
    p.add_argument(
        "--prefix-interval",
        type=int,
        default=256,
        help="FP32 分段間距，低精度輸入長度須超過此值，預設 256",
    )
    p.add_argument("--enable-auto-tool-choice", action="store_true")
    p.add_argument("--tool-call-parser", default=None)
    p.add_argument("--reasoning-parser", default="")
    p.add_argument("--speculative-config", "-sc", default=None)
    # 跑起來必需的 vLLM 同名 flag
    p.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float32", "float16"))
    p.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=8192,
        help=(
            "prefill 併批預算，啟用分段時限制每步讀入的 token 數。"
            "未啟用時，單條超長輸入仍會單獨成批執行"
        ),
    )
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-gpu-blocks-override", type=int, default=None)
    p.add_argument(
        "--max-num-queued-reqs", type=int, default=512, help="還沒結束的 request 上限，超過回 503"
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--generation-config",
        default="auto",
        help="auto：讀模型的 generation_config.json；vllm：不讀",
    )
    return p


def _human_readable_int(value: str) -> int:
    """vllm/utils/argparse_utils.py:30-74 `human_readable_int`：小寫是 10 進位（1k=1000），大寫是 2 進位（1K=1024）。"""
    value = value.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgGtT])", value)
    if match:
        number, suffix = match.groups()
        decimal = {"k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12}
        binary = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}
        if suffix in decimal:
            return int(float(number) * decimal[suffix])
        try:
            return int(number) * binary[suffix]
        except ValueError as e:
            raise argparse.ArgumentTypeError(
                f"Decimals are not allowed with binary suffixes like {suffix}. "
                f"Did you mean to use {number}{suffix.lower()} instead?"
            ) from e
    return int(value)


def _parse_len(value: str) -> int:
    """vllm/utils/argparse_utils.py:77-94 `human_readable_int_or_auto`：-1 或 auto 表示自動配合記憶體。"""
    value = value.strip()
    if value == "-1" or value.lower() == "auto":
        return -1
    return _human_readable_int(value)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        flags = sorted({u.split("=")[0] for u in unknown if u.startswith("-")}) or unknown
        parser.error("不支援的參數：" + ", ".join(flags) + "（支援的 flag 見 --help）")
    problems = []
    if args.tensor_parallel_size != 1:
        problems.append("--tensor-parallel-size 目前只支援 1")
    if args.prefix_entries <= 0:
        problems.append("--prefix-entries 必須大於 0")
    if args.prefix_interval <= 0:
        problems.append("--prefix-interval 必須大於 0")
    if args.enable_prefix_caching:
        if args.block_size <= 0 or args.prefix_interval % args.block_size:
            problems.append("--prefix-interval 必須是正整數 --block-size 的倍數")
        if args.prefix_interval > args.max_num_batched_tokens:
            problems.append("--prefix-interval 不能超過 --max-num-batched-tokens")
    if args.speculative_config:
        problems.append("--speculative-config 僅有離線實驗，HTTP 尚未支援")
    if args.reasoning_parser and args.reasoning_parser not in REASONING_PARSERS:
        problems.append(
            f"--reasoning-parser 只支援 {REASONING_PARSERS}，收到 {args.reasoning_parser!r}"
        )
    if args.tool_call_parser is not None and args.tool_call_parser not in TOOL_PARSERS:
        problems.append(f"--tool-call-parser 只支援 {TOOL_PARSERS}，收到 {args.tool_call_parser!r}")
    if args.enable_auto_tool_choice and args.tool_call_parser is None:
        problems.append("--enable-auto-tool-choice 需要同時設定 --tool-call-parser（和 vLLM 相同）")
    if args.generation_config not in ("auto", "vllm"):
        problems.append("--generation-config 只支援 auto 與 vllm")
    if problems:
        parser.error("；".join(problems))
    return args


def fingerprint() -> str:
    commit = os.environ.get("LLM_ENGINE_COMMIT")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "--short=8", "HEAD"],
                cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
            ).stdout.strip()  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            commit = "dev"
    return f"llm-engine-{commit}"


def resolve_chunked_prefill(args, dtype) -> bool:
    import torch

    requested = args.enable_chunked_prefill
    if not args.enable_prefix_caching:
        return bool(requested)
    required = dtype == torch.float32
    if requested is not None and requested != required:
        flag = "--no-enable-chunked-prefill" if required else "--enable-chunked-prefill"
        raise SystemExit(f"--enable-prefix-caching with {dtype} conflicts with {flag}")
    return required


def load_serving_model(path, dtype, device, profile):
    """Use the offline path unless the operator explicitly opts into the sm89 proxy."""
    import torch

    from engine.kernels.registry import DEFAULT_PREFER, FAST_PREFILL, TRITON_RMS_NORM, detect_arch
    from engine.loader.safetensors import load_qwen3_8
    from engine.models.config import Qwen3_8Config

    if profile == "default":
        return load_qwen3_8(path, dtype, device)
    if profile not in ("local", "graphs", "accelerated"):
        raise ValueError("TOBOGGAN_PROFILE must be default, local, graphs or accelerated")
    if dtype != torch.bfloat16 or detect_arch(device) != "sm89":
        raise ValueError("opt-in profiles require sm89 BF16")
    cfg = Qwen3_8Config.from_dir(Path(path))
    if (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.head_dim,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    ) != (24, 1024, 256, 16, 128, 128):
        raise ValueError("opt-in profiles require the tested 0.8B model dimensions")
    sizes = () if profile == "local" else (2, 8)
    prefer = DEFAULT_PREFER
    if profile == "accelerated":
        prefer = (FAST_PREFILL, TRITON_RMS_NORM, *prefer)
    return load_qwen3_8(
        path,
        dtype,
        device,
        prefer=prefer,
        request_local=True,
        hf_conv=True,
        decode_graphs=sizes,
        share_graph_state=bool(sizes),
    )


def configure_muse(args, model_dir: Path, device: str, dtype, profile: str) -> bool:
    """Select the pinned text release before allocating any device tensors."""
    import torch

    config = json.loads((model_dir / "config.json").read_text())
    if args.max_num_seqs is None:
        args.max_num_seqs = 1 if config.get("model_type") == "muse_glimmer" else 32
    if config.get("model_type") != "muse_glimmer":
        if args.tool_call_parser == "muse":
            raise SystemExit("--tool-call-parser muse requires a Muse model")
        return False
    if profile != "default" or device != "cuda" or dtype != torch.bfloat16:
        raise SystemExit("Muse 30B requires CUDA BF16 with the default profile")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("Muse requires native BF16")
    if args.reasoning_parser or args.tool_call_parser not in (None, "muse"):
        raise SystemExit("Muse chat handles recipients internally, use --tool-call-parser muse")
    if args.max_model_len is None:
        args.max_model_len = 8192
    if not 1 <= args.max_model_len <= 8192 or not 1 <= args.max_num_seqs <= 8:
        raise SystemExit("Muse M5 requires --max-model-len 1..8192 and --max-num-seqs 1..8")
    if args.num_gpu_blocks_override is not None:
        raise SystemExit("Muse sizes the cache from context length and concurrency")
    if args.block_size < 1 or not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("invalid Muse cache budget")
    return True


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    api_key = os.environ.get("TOBOGGAN_API_KEY")
    if api_key is None and args.host not in ("127.0.0.1", "::1"):
        raise SystemExit("Set TOBOGGAN_API_KEY before binding outside 127.0.0.1 or ::1")
    if api_key is not None:
        from engine.server.auth import key_digest

        try:
            key_digest(api_key)  # Reject bad configuration before loading weights.
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # serving 路徑不連 Hub（計畫第 10 節）
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    import uvicorn

    from engine.core.engine import EngineConfig, LLMEngine
    from engine.core.scheduler import SchedulerConfig
    from engine.frontend.tokenizer import Tokenizer
    from engine.server.app import Server, ServerConfig, build_app
    from engine.server.async_engine import AsyncEngine
    from engine.server.protocol import load_generation_defaults

    model_dir = Path(args.model).expanduser()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {
        "auto": torch.bfloat16 if device == "cuda" else torch.float32,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }[args.dtype]
    args.enable_chunked_prefill = resolve_chunked_prefill(args, dtype)
    log.info("載入 %s（%s、%s）", model_dir, device, dtype)
    profile = os.environ.get("TOBOGGAN_PROFILE", "default")
    if args.enable_prefix_caching and profile != "default":
        raise SystemExit("--enable-prefix-caching requires TOBOGGAN_PROFILE=default")
    muse = configure_muse(args, model_dir, device, dtype, profile)
    if muse:
        from engine.loader.muse import load_muse
        from engine.models.muse import MuseForCausalLM
        from tools.muse_preflight import inspect_release

        release = inspect_release(model_dir)
        log.info(
            "Muse %s BF16 text, chat, streaming, tools=%s",
            release["revision"],
            args.enable_auto_tool_choice,
        )
        model = MuseForCausalLM(load_muse(model_dir, dtype, device))
    else:
        model, _report = load_serving_model(model_dir, dtype, device, profile)
        if args.enable_prefix_caching and dtype != torch.float32:
            model.request_local = True
        log.info("profile=%s kernels=%s", profile, model.K.chosen)
    tok = Tokenizer(model_dir)

    spec = model.cache_spec
    block_bytes = args.block_size * spec.kv_bytes_per_token
    entries = args.prefix_entries if args.enable_prefix_caching else 0
    reserved = entries * spec.state_bytes_per_seq
    if entries:
        if dtype != torch.float32:
            reserved += entries * (block_bytes + model.cfg.hidden_size * dtype.itemsize)
            log.warning("低精度只重用完全相同的提示，保留整段讀取。interval 為嚴格長度下限。")
        alignment = getattr(model, "prefill_alignment", 1)
        if args.prefix_interval % alignment:
            raise SystemExit(f"--prefix-interval 必須是模型 prefill_alignment {alignment} 的倍數")
        log.warning(
            "啟用前綴快取，整個實例僅限單一信任範圍。entries=%d interval=%d state_budget_bytes=%d",
            entries,
            args.prefix_interval,
            reserved,
        )
    if args.num_gpu_blocks_override is not None and not entries:
        num_blocks = args.num_gpu_blocks_override
    elif device == "cuda":
        # vLLM 的語意：--gpu-memory-utilization 是這個 instance 自己的上限（佔整張卡的比例），
        # 不扣其他 process 用掉的；但啟動時可用記憶體要夠（vllm/v1/worker/utils.py 的 request_memory）。
        free, total = torch.cuda.mem_get_info()
        requested = total * args.gpu_memory_utilization
        ours = torch.cuda.memory_reserved()  # 權重載入後本 process 已經佔用的
        if free + ours < requested:
            raise SystemExit(
                f"GPU 可用記憶體 {(free + ours) / 2**30:.2f} GiB 少於 --gpu-memory-utilization "
                f"要求的 {requested / 2**30:.2f} GiB（其他 process 佔用了一部分），請調低這個值"
            )
        budget = requested - ours
        budget -= args.max_num_seqs * spec.state_bytes_per_seq + CUDA_RESERVE_BYTES + reserved
        if not muse and model.decode_graphs is not None:
            # M4-F: 31.29 MiB of resident allocations, rounded up. Retain
            # CUDA_RESERVE_BYTES for activations and allocator overhead.
            budget -= 32 << 20
        num_blocks = int(budget // block_bytes)
    else:
        num_blocks = (CPU_KV_BYTES - reserved) // block_bytes
    if entries and args.num_gpu_blocks_override is not None:
        if args.num_gpu_blocks_override > num_blocks:
            raise SystemExit("--num-gpu-blocks-override 超過預留前綴狀態後可用的 KV 容量")
        num_blocks = args.num_gpu_blocks_override
    if muse:
        # A 1M-position checkpoint does not require allocating every remaining byte.
        blocks_per_seq = (args.max_model_len + args.block_size - 1) // args.block_size
        needed = blocks_per_seq * args.max_num_seqs
        if num_blocks < needed:
            raise SystemExit(
                f"Muse needs {needed} KV blocks for the requested concurrency, got {num_blocks}"
            )
        num_blocks = needed
    if num_blocks <= 0:
        raise SystemExit(
            f"KV cache 沒有空間（算出 {num_blocks} 個 block），請調整 --gpu-memory-utilization"
        )
    capacity = num_blocks * args.block_size
    model_max = model.cfg.max_position_embeddings or capacity
    if args.max_model_len == -1:  # vLLM 的 -1/auto：放得下就用模型的上限，放不下就降到放得下的長度
        max_model_len = min(model_max, capacity)
        if max_model_len < model_max:
            log.warning(
                "KV cache 只放得下 %d 個 token，max_model_len 從 %d 降為 %d",
                capacity,
                model_max,
                max_model_len,
            )
    elif args.max_model_len is None:  # vLLM：沒指定就用模型的上限，放不下時啟動失敗
        max_model_len = model_max
        if max_model_len > capacity:
            raise SystemExit(
                f"模型的最大長度 {model_max} 超過 KV cache 容量 {capacity} 個 token。"
                "請調高 --gpu-memory-utilization，或用 --max-model-len 指定較小的值（-1 表示自動配合記憶體）"
            )
    else:
        max_model_len = args.max_model_len
        if max_model_len > capacity:
            raise SystemExit(
                f"--max-model-len {max_model_len} 超過 KV cache 容量 {capacity} 個 token"
            )
    log.info(
        "KV cache：%d 個 block × %d token，max_model_len=%d",
        num_blocks,
        args.block_size,
        max_model_len,
    )

    eos = tuple(
        dict.fromkeys(
            [
                *model.cfg.eos_token_ids,
                *([tok.eos_token_id] if tok.eos_token_id is not None else []),
            ]
        )
    )
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=num_blocks,
            prefix_entries=entries,
            prefix_interval=args.prefix_interval,
            block_size=args.block_size,
            scheduler=SchedulerConfig(
                max_num_seqs=args.max_num_seqs,
                chunked_prefill=args.enable_chunked_prefill,
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_model_len=max_model_len,
            ),
            seed=args.seed,
            eos_token_ids=eos,
        ),
    )
    names = args.served_model_name or [args.model]
    defaults = load_generation_defaults(model_dir) if args.generation_config == "auto" else {}
    if defaults:
        log.info("generation_config.json 的 sampling 預設值：%s", json.dumps(defaults))
    server = Server(
        ServerConfig(
            served_names=names,
            model_root=args.model,
            max_model_len=max_model_len,
            reasoning_parser=args.reasoning_parser or None,
            tool_parser=args.tool_call_parser if args.enable_auto_tool_choice else None,
            generation_defaults=defaults,
            fingerprint=fingerprint(),
            muse=muse,
        ),
        AsyncEngine(engine, max_queued=args.max_num_queued_reqs),
        tok,
    )
    uvicorn.run(
        build_app(server, api_key=api_key),
        host=args.host,
        port=args.port,
        log_level="info",
        # Uvicorn access logs include the full query string, even for rejected requests.
        access_log=api_key is None,
    )


if __name__ == "__main__":
    main()
