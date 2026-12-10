"""逐層比對 engine 與 golden（計畫 M1 的 tools/layerdiff）。

對每個 golden prompt：
  1. frontend：engine 的 tokenizer 與 chat template 產生的 token id 要和 golden 的 input_ids 完全相同。
  2. 用 engine 對整段 input_ids 做一次 prefill，hook 收集 embed、每層輸出、final，以及短 prompt 才有的子模組
     輸出，在 golden 存下的位置上比較：
       - 整體相對誤差 ||engine - golden|| / ||golden||（計畫第 8 節的「每層相對誤差」）
       - 逐位置相對誤差的最大值：局部的錯誤（例如最後一個不滿 64 的 chunk）會被整體平均稀釋，這個抓得到
  3. 每個位置的 top-1 token。golden 的 top-1 與 top-2 差距在 tie_margin 以內的不一致算「同分」，不算失敗。
  4. 用 engine 的 cache 路徑（GDN 單步遞迴加 KV cache）跑和 golden 一樣長的 greedy，找第一個不同的 token；
     分歧點上 engine 自己的 logits 兩個候選差距在 tie_margin 以內時算「同分分歧」。

依計畫的做法，誤差超標時要先在 fp32 重跑同一層，分辨是邏輯錯誤還是精度累積；這個工具只負責指出第一個
超標的位置。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from engine.cache.contiguous import SequenceCache
from engine.core.greedy import greedy
from engine.core.sequence import Batch

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


@dataclass(frozen=True)
class Tolerance:
    layer: float  # 整體相對誤差的上限（計畫第 8 節：fp32 1e-5、bf16 1e-2）
    position: float  # 逐位置相對誤差最大值的上限
    tie_margin: float  # logits 差距在這以內的兩個 token 視為同分


# 真實權重用（tiny-config 的測試有自己的門檻，仍是計畫的 1e-5）。2026-12-10 在 Qwen3.5-0.8B 的 20 個 prompt 上實測：
# - fp32：layer 最大 1.77e-5、position 最大 3.50e-5（三個 tool prompt；其他都在 5.2e-6 以下）。對 HF fp64 量過，
#   本引擎 fp32 與 HF fp32 離 fp64 一樣遠（6.4e-6 與 5.9e-6），是 fp32 的累積誤差，不是邏輯錯誤；
#   layer 設 5e-5，留約 3 倍空間。
# - bf16：CPU 上和 HF 逐位元相同（誤差 0）。GPU 的 kernel 不同，先用計畫第 8 節的 1e-2，GPU 實測後再調。
# 依據見 docs/devlog/2026-12-09-m1-reference-engine.md
DEFAULT_TOL = {
    "fp32": Tolerance(layer=5e-5, position=1e-4, tie_margin=1e-3),
    "bf16": Tolerance(layer=1e-2, position=5e-2, tie_margin=0.25),
}

# 同一層裡子模組的執行順序，用來決定「第一個超標」
_SUB_ORDER = {
    "input_layernorm": 0,
    "linear_attn": 1,
    "self_attn": 1,
    "post_attention_layernorm": 2,
    "mlp": 3,
}


class GoldenMismatch(RuntimeError):
    """golden 和這次的比對對不上（dtype、結構），不是數值誤差。"""


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    denom = b.norm()
    if denom == 0:
        return float((a - b).norm())
    return float((a - b).norm() / denom)


def per_position_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, int]:
    """[P, ...] 的每個位置各算一次相對誤差，回傳 (最大值, 所在的 index)。"""
    a, b = a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1)
    num = (a - b).norm(dim=-1)
    denom = b.norm(dim=-1)
    rel = torch.where(denom > 0, num / denom.clamp_min(1e-30), num)
    i = int(rel.argmax())
    return float(rel[i]), i


class Capture:
    """在 engine 的模組上掛 forward hook。key 和 golden 一樣：embed、layer.NNN、final、module.model.layers.N.x。"""

    def __init__(self, model):
        self.outputs: dict[str, torch.Tensor] = {}
        targets = {"embed": model.embed_tokens, "final": model.norm}
        for i, layer in enumerate(model.layers):
            targets[f"layer.{i:03d}"] = layer
            for name in _SUB_ORDER:
                if hasattr(layer, name):
                    targets[f"module.model.layers.{i}.{name}"] = getattr(layer, name)
        self._handles = [m.register_forward_hook(self._hook(k)) for k, m in targets.items()]

    def _hook(self, key: str):
        def fn(_module, _inputs, output):
            self.outputs[key] = output.detach().float().cpu()

        return fn

    def close(self) -> None:
        for h in self._handles:
            h.remove()


def execution_order(key: str) -> tuple:
    """embed → 每一層（子模組照執行順序，最後是整層的輸出）→ final。"""
    if key == "embed":
        return (-1, 0, 0)
    if key == "final":
        return (math.inf, 0, 0)
    if key.startswith("layer."):
        return (int(key.split(".")[1]), 1, 0)
    parts = key.split(".")  # module.model.layers.N.name
    return (int(parts[3]), 0, _SUB_ORDER.get(parts[4], 99))


def scan_golden(golden_dir: Path, expected: list[str]) -> tuple[list[str], dict[str, str]]:
    """回傳 (可以比對的 prompt, {不能比對的 prompt: 原因})。expected 以外的檔案不看。"""
    ok: list[str] = []
    missing: dict[str, str] = {}
    for pid in expected:
        meta_path = golden_dir / f"{pid}.json"
        if not meta_path.is_file():
            missing[pid] = "沒有 golden（還沒產生，或正在產生）"
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("status") != "ok":
            missing[pid] = f"golden 的狀態是 {meta.get('status')!r}：{meta.get('error', '')}"
        elif not (golden_dir / meta["file"]).is_file():
            missing[pid] = f"找不到 {meta['file']}"
        else:
            ok.append(pid)
    return ok, missing


def _top1(model, final: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """每個位置的 top-1，和 golden 一樣用 topk 取（同分時的選法一致）。"""
    out = []
    for start in range(0, final.shape[0], chunk):
        logits = model.logits(final[start : start + chunk]).float()
        out.append(logits.topk(1, dim=-1).indices[:, 0].cpu())
    return torch.cat(out).to(torch.int64)


def encode_prompt(tokenizer, prompt, thinking: dict) -> list[int]:
    """用 engine 的 frontend 把固定 prompt 轉成 token id（raw 直接 encode，chat 套 chat template）。"""
    if prompt.kind == "raw":
        return tokenizer.encode(prompt.text)
    if prompt.thinking not in thinking:
        raise GoldenMismatch(f"設定檔的 golden.thinking 缺少 {prompt.thinking!r}")
    return tokenizer.apply_chat_template(
        prompt.messages, tools=prompt.tools, **thinking[prompt.thinking]
    )


def check_frontend(tokenizer, prompt, thinking: dict, golden_ids: list[int]) -> dict:
    ids = encode_prompt(tokenizer, prompt, thinking)
    first = next((i for i, (a, b) in enumerate(zip(ids, golden_ids, strict=False)) if a != b), None)
    if first is None and len(ids) != len(golden_ids):
        first = min(len(ids), len(golden_ids))
    return {"match": ids == golden_ids, "first_diff": first, "n_tokens": len(ids)}


@torch.inference_mode()
def diff_prompt(
    model,
    golden_dir: Path,
    prompt_id: str,
    dtype: torch.dtype,
    tol: Tolerance,
    run_greedy: bool,
    frontend=None,
) -> dict:
    """frontend 是 (tokenizer, Prompt, thinking) 或 None（不檢查）。"""
    started = time.time()
    meta = json.loads((golden_dir / f"{prompt_id}.json").read_text())
    gold = load_file(str(golden_dir / meta["file"]))
    if gold["embed"].dtype != dtype:
        raise GoldenMismatch(f"golden 是 {gold['embed'].dtype}，這次比對的是 {dtype}")
    ids = gold["input_ids"].tolist()
    positions = gold["positions"]
    result: dict = {"prompt": prompt_id, "n_tokens": len(ids), "saved_positions": positions.numel()}

    if frontend is not None:
        tokenizer, prompt, thinking = frontend
        result["frontend"] = check_frontend(tokenizer, prompt, thinking, ids)

    capture = Capture(model)
    try:
        cache = SequenceCache.for_model(model, len(ids))
        final = model.forward(Batch.single(ids, 0, True, model.device), cache, all_positions=True)
    finally:
        capture.close()

    # 1. 逐層
    layers = []
    for key in gold:
        if not (key in ("embed", "final") or key.startswith(("layer.", "module."))):
            continue
        if "#" in key:
            continue  # tuple 的其他元素（attention weights 等），engine 沒有對應
        if key not in capture.outputs:
            raise GoldenMismatch(f"engine 沒有產生 {key}")
        mine = capture.outputs[key][positions]
        if mine.shape != gold[key].shape:
            raise GoldenMismatch(
                f"{key} 的形狀 {tuple(mine.shape)} 和 golden {tuple(gold[key].shape)} 不同"
            )
        err = rel_err(mine, gold[key])
        pos_err, pos_i = per_position_rel(mine, gold[key])
        layers.append(
            {
                "key": key,
                "rel_err": err,
                "max_position_rel_err": pos_err,
                "max_position": int(positions[pos_i]),
                "ok": err <= tol.layer and pos_err <= tol.position,
            }
        )
    layers.sort(key=lambda x: execution_order(x["key"]))
    first_bad = next((x["key"] for x in layers if not x["ok"]), None)

    # 2. logits：golden 存的是每個位置的 top-k（不只存下 hidden 的那些位置），分段算避免 [T, vocab] 太大
    top1 = _top1(model, final)
    gold_top1 = gold["topk_indices"][:, 0].to(torch.int64)
    if top1.shape != gold_top1.shape:
        raise GoldenMismatch(
            f"golden 的 top-k 有 {gold_top1.numel()} 個位置，engine 算出 {top1.numel()} 個"
        )
    gold_values = gold["topk_values"].float()
    if gold_values.shape[1] >= 2:
        gold_margin = (gold_values[:, 0] - gold_values[:, 1]).tolist()
    else:
        gold_margin = [math.inf] * gold_values.shape[0]
    mismatch = (top1 != gold_top1).nonzero().flatten().tolist()
    ties = [i for i in mismatch if gold_margin[i] <= tol.tie_margin]
    real = [i for i in mismatch if gold_margin[i] > tol.tie_margin]

    result.update(
        {
            "layers": layers,
            "first_layer_over_tol": first_bad,
            "max_layer_rel_err": max((x["rel_err"] for x in layers), default=0.0),
            "max_position_rel_err": max((x["max_position_rel_err"] for x in layers), default=0.0),
            "final_rel_err": next((x["rel_err"] for x in layers if x["key"] == "final"), None),
            "logits_last_rel_err": rel_err(
                model.logits(final[-1:]).float().cpu()[0], gold["logits_last"]
            ),
            "top1_mismatch_positions": real,
            "top1_near_tie_positions": ties,
            "top1_mismatch_golden_margin": [gold_margin[i] for i in mismatch],
        }
    )

    # 3. greedy（cache 路徑）
    if run_greedy:
        result["greedy"] = _greedy(model, ids, gold["greedy_ids"].tolist(), tol, meta)

    greedy_ok = not run_greedy or result["greedy"]["status"] != "diverged"
    frontend_ok = "frontend" not in result or result["frontend"]["match"]
    result["ok"] = first_bad is None and not real and greedy_ok and frontend_ok
    result["seconds"] = round(time.time() - started, 2)
    return result


def _greedy(model, ids: list[int], gold_greedy: list[int], tol: Tolerance, meta: dict) -> dict:
    if not gold_greedy:
        return {"length": 0, "status": "match", "first_diff": None}
    steps: list[torch.Tensor] = []
    mine = greedy(
        model, ids, len(gold_greedy), stop_at_eos=False, on_logits=lambda lg: steps.append(lg)
    )
    first = next(
        (i for i, (a, b) in enumerate(zip(mine, gold_greedy, strict=True)) if a != b), None
    )
    out = {
        "length": len(gold_greedy),
        "first_diff": first,
        # HF 自己的整段 forward 與 cache 路徑在這個 prompt 上是否一致（golden 產生時記錄的）
        "golden_teacher_forced": meta.get("teacher_forced"),
    }
    if first is None:
        out["status"] = "match"
    else:
        logits = steps[first]
        gap = float(logits[mine[first]] - logits[gold_greedy[first]])
        out["engine_margin_at_diff"] = gap
        out["status"] = "near_tie" if gap <= tol.tie_margin else "diverged"
    return out
