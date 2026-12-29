"""從 safetensors checkpoint 載入權重。

規則：
  - 只讀本機路徑，不連網路，不執行 checkpoint 附帶的任何程式碼。
  - checkpoint 的 key 去掉 `model.language_model.`（VLM 格式）或 `model.`（純文字格式）後要和模型的參數
    名稱完全對上。缺少、多出、形狀不合都直接報錯，不默默略過。
  - 刻意不載入的部分（vision encoder、MTP）列在 IGNORED_PREFIXES，回報裡會寫跳過了幾個。
  - 所有參數轉成同一個 dtype，和 HF `from_pretrained(dtype=...)` 的行為相同（Qwen3.5 沒有保留 fp32 的模組）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from engine.kernels.registry import DEFAULT_PREFER, HF_CONV, detect_arch, resolve
from engine.models.config import Qwen3_8Config
from engine.models.qwen3_8 import Qwen3_8ForCausalLM

PREFIXES = ("model.language_model.", "model.")
TOP_LEVEL = ("lm_head.",)
IGNORED_PREFIXES = ("model.visual.", "mtp.")


class LoadError(RuntimeError):
    pass


@dataclass
class LoadReport:
    files: list[str]
    loaded: int = 0
    ignored: dict[str, int] = field(default_factory=dict)


def checkpoint_files(path: Path) -> list[Path]:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        files = [path / n for n in names]
    elif (path / "model.safetensors").is_file():
        files = [path / "model.safetensors"]
    else:
        raise LoadError(f"{path} 裡沒有 model.safetensors 或 model.safetensors.index.json")
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise LoadError(f"index 列出的檔案不存在：{missing[:3]}")
    return files


def map_name(key: str) -> str | None:
    """checkpoint 的 key → 模型的參數名稱；刻意不載入的回傳 None。認不得的原樣回傳，讓呼叫端報錯。"""
    if key.startswith(IGNORED_PREFIXES):
        return None
    if key.startswith(TOP_LEVEL):
        return key
    for prefix in PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_qwen3_8(
    path: str | Path,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    prefer=DEFAULT_PREFER,
    *,
    request_local: bool = False,
    hf_conv: bool = False,
    decode_graphs: tuple[int, ...] = (),
    share_graph_state: bool = False,
) -> tuple[Qwen3_8ForCausalLM, LoadReport]:
    path = Path(path)
    cfg = Qwen3_8Config.from_dir(path)
    arch = detect_arch(device)
    if hf_conv:
        if arch != "sm89" or dtype != torch.bfloat16:
            raise ValueError("hf_conv 只驗證過 sm89 BF16")
        prefer = (HF_CONV, *prefer)
    K = resolve(arch, prefer)
    with torch.device("meta"):
        model = Qwen3_8ForCausalLM(cfg, K, request_local=request_local)
    if share_graph_state and not decode_graphs:
        raise ValueError("share_graph_state 需要指定 decode_graphs")
    if decode_graphs:
        from engine.models.decode_graphs import DecodeGraphs

        if arch != "sm89" or dtype != torch.bfloat16 or not request_local:
            raise ValueError("decode graphs 需要 sm89 BF16 及 request_local")
        model.decode_graphs = DecodeGraphs(decode_graphs, shared_state=share_graph_state)
    expected = {name: p.shape for name, p in model.named_parameters()}

    files = checkpoint_files(path)
    report = LoadReport(files=[f.name for f in files])
    state: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    tied_lm_head: torch.Tensor | None = None
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for key in f.keys():
                name = map_name(key)
                if name == "lm_head.weight" and cfg.tie_word_embeddings:
                    # tie 的模型用 embed_tokens 當 lm_head；checkpoint 另外存的這一份要和它相同才能丟掉
                    tied_lm_head = f.get_tensor(key)
                    report.ignored["lm_head.weight (tied)"] = 1
                    continue
                if name is None:
                    prefix = next(p for p in IGNORED_PREFIXES if key.startswith(p))
                    report.ignored[prefix] = report.ignored.get(prefix, 0) + 1
                    continue
                if name not in expected:
                    unexpected.append(key)
                    continue
                if name in state:
                    raise LoadError(f"{name} 在 checkpoint 裡出現不只一次（最後一次是 {key}）")
                tensor = f.get_tensor(key)
                if tuple(tensor.shape) != tuple(expected[name]):
                    raise LoadError(
                        f"{key} 的形狀是 {tuple(tensor.shape)}，模型預期 {tuple(expected[name])}"
                    )
                state[name] = tensor.to(device=device, dtype=dtype)
    if unexpected:
        raise LoadError(f"checkpoint 有模型沒有的參數（{len(unexpected)} 個）：{unexpected[:5]}")
    missing = sorted(set(expected) - set(state))
    if missing:
        raise LoadError(f"checkpoint 缺少這些參數（{len(missing)} 個）：{missing[:5]}")
    if tied_lm_head is not None:
        embed = state["embed_tokens.weight"]
        if not torch.equal(tied_lm_head.to(device=embed.device, dtype=embed.dtype), embed):
            raise LoadError(
                "config 寫 tie_word_embeddings = true，但 checkpoint 的 lm_head.weight 和 "
                "embed_tokens 不同"
            )
    model.load_state_dict(state, strict=True, assign=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    report.loaded = len(state)
    return model, report
