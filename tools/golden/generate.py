"""用 HF transformers 產生 golden：每層 hidden state、最終 logits、greedy 輸出（M0）。

Reference 實作（transformers==5.27.0，PyPI release）：
  - transformers/models/qwen3_5/modeling_qwen3_5.py      Qwen3.8-27B（config.json 的 model_type 是 qwen3_5）
  - transformers/models/qwen4_moe/modeling_qwen4_moe.py  Qwen4-35B-A3B（model_type 是 qwen4_moe）

兩個 checkpoint 的 architectures 都是 *ForConditionalGeneration（含 vision encoder）。這裡用
AutoModelForCausalLM 載入純文字的部分；tests/tiny 驗證過兩種載入方式的 logits 完全相同。

幾個不明顯、但會影響 golden 內容的決定：

1. 不用 output_hidden_states。transformers 回傳的最後一個 hidden state 是過了 final norm 之後的值，
   拿不到最後一層的原始輸出。這裡改用 forward hook，分別存 embed、每一層的輸出，以及 final
   （lm_head 的輸入：Qwen3.8 是 model.norm，Qwen4 是 model.hyper_connection_mixer）。
   Qwen4 每層的輸出是 hc_count 條 residual stream 接在一起，最後一維是 hc_count × hidden_size。
2. 預設只走純 PyTorch 的 reference 路徑。transformers 有三種方式會把 GDN、causal conv、RMSNorm 等換成
   加速 kernel，這裡全部關掉（見 use_reference_kernels）：
     a. Hub kernels：`from_pretrained` 的 use_kernels 預設是 True，在 CUDA 上會從 Hub 載入 kernel。
        離線環境裡這會直接失敗；cache 裡剛好有的話，golden 會悄悄變成那些 kernel 的輸出。
     b. `fla` 套件裝了以後，GDN 會改用它的 Triton kernel。
     c. `causal_conv1d` 套件裝了以後，causal conv 會改用它的 CUDA kernel。
3. 載入時只要有 missing / mismatched key 就中止。權重沒載到會變成隨機初始化，跑得動但數值全錯。
4. 模型有任何一部分被放到 CPU 或磁碟就中止。device_map="auto" 在 GPU 放不下時不會報錯，
   只會變得非常慢，把整個時限耗掉。

用法：
  python -m tools.golden --config configs/m0.toml --model qwen3_8_27b --dtype bf16

Exit code：0 全部成功；3 有 prompt 失敗（manifest 仍然完整）；2 設定或載入錯誤；其他是未預期的例外。
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.common.config import ConfigError, load_config, model_config
from tools.common.stats import tensor_stats
from tools.common.version import read_version, sha256_file, sha256_text
from tools.golden.prompts import Prompt, select

SCHEMA = 2
EXIT_PROMPT_FAILED = 3
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
OPTIONAL_KERNEL_PACKAGES = ("fla", "causal_conv1d")
# 每一層的直接子模組：input_layernorm、linear_attn / self_attn、post_attention_layernorm、mlp ⋯⋯
DEFAULT_MODULE_REGEX = r"^model\.layers\.\d+\.[A-Za-z_]+$"
FINAL_MODULES = ("norm", "hyper_connection_mixer")
# 這些檔案決定 golden 的內容；任何一個改了，舊的 golden 就不能沿用
_GOLDEN_SOURCES = ("generate.py", "prompts.py")


class GoldenError(RuntimeError):
    pass


@dataclass(frozen=True)
class Options:
    max_new_tokens: int
    module_regex: str | None
    module_max_tokens: int
    max_saved_positions: int
    topk: int

    @classmethod
    def from_config(cls, golden: dict) -> Options:
        return cls(
            max_new_tokens=int(golden.get("max_new_tokens", 256)),
            module_regex=golden.get("module_regex", DEFAULT_MODULE_REGEX) or None,
            module_max_tokens=int(golden.get("module_max_tokens", 256)),
            max_saved_positions=int(golden.get("max_saved_positions", 4096)),
            topk=int(golden.get("topk", 20)),
        )


def use_reference_kernels(gdn_impl: str) -> dict:
    """gdn_impl = "torch" 時關掉所有加速 kernel 的來源，讓 transformers 走純 PyTorch 路徑。

    必須在第一次 import transformers 的模型模組之前呼叫：fla 與 causal_conv1d 的實作是在
    import 時選定的。Hub kernels 則是在 from_pretrained 時才讀環境變數。
    """
    if gdn_impl not in ("torch", "auto"):
        raise ConfigError(f"gdn_impl 只能是 torch 或 auto，收到 {gdn_impl!r}")
    found = {}
    for name in OPTIONAL_KERNEL_PACKAGES:
        if sys.modules.get(name, 0) is None:
            found[name] = "blocked"
            continue
        found[name] = "installed" if importlib.util.find_spec(name) is not None else "absent"
    if gdn_impl == "torch":
        already = sorted(
            m for m in sys.modules if re.match(r"transformers\.models\.qwen\w*\.modeling", m)
        )
        if already and "installed" in found.values():
            raise GoldenError(
                f"模型模組已經 import（{already}），來不及擋掉 {OPTIONAL_KERNEL_PACKAGES}。"
                "請在新的 process 執行。"
            )
        for name in OPTIONAL_KERNEL_PACKAGES:
            sys.modules[name] = None  # 之後 import 會直接 ImportError
        os.environ["USE_HUB_KERNELS"] = "NO"
    return {
        "gdn_impl": gdn_impl,
        "packages": found,
        "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
    }


def _max_memory(raw: dict | None) -> dict | None:
    if not raw:
        return None
    return {int(k) if str(k).isdigit() else k: v for k, v in raw.items()}


def load_model(path: Path, dtype: str, golden: dict, gdn_impl: str):
    from transformers import AutoModelForCausalLM

    device_map = golden.get("device_map", "auto")
    kwargs = {
        "dtype": DTYPES[dtype],
        "local_files_only": True,
        "output_loading_info": True,
        "use_safetensors": True,
        "device_map": device_map,
        "trust_remote_code": bool(golden.get("trust_remote_code_model", False)),
    }
    if gdn_impl == "torch":
        kwargs["use_kernels"] = False
    if max_memory := _max_memory(golden.get("max_memory")):
        kwargs["max_memory"] = max_memory
    model, info = AutoModelForCausalLM.from_pretrained(str(path), **kwargs)

    bad = {k: list(info.get(k) or []) for k in ("missing_keys", "mismatched_keys", "error_msgs")}
    if any(bad.values()):
        detail = {k: v[:10] for k, v in bad.items() if v}
        raise GoldenError(f"權重沒有完整載入，golden 會是錯的：{detail}")
    if gdn_impl == "torch" and getattr(model, "use_kernels", False):
        raise GoldenError("模型載入後 use_kernels 仍然是 True，golden 不會是純 PyTorch 路徑的輸出")
    placed = {str(d) for d in (getattr(model, "hf_device_map", None) or {}).values()}
    offloaded = sorted(placed & {"cpu", "disk"})
    if offloaded and device_map != "cpu" and not golden.get("allow_cpu_offload", False):
        raise GoldenError(
            f"GPU 放不下，模型有一部分被放到 {offloaded}。這樣跑會非常慢。"
            "要接受的話在設定檔設 allow_cpu_offload = true，或用 max_memory 調整。"
        )
    unexpected = sorted(info.get("unexpected_keys") or [])
    loading = {
        "unexpected_keys": len(unexpected),
        "unexpected_sample": unexpected[:20],
        "use_kernels": bool(getattr(model, "use_kernels", False)),
    }
    return model.eval(), loading


def load_tokenizer(model_path: Path, golden: dict):
    from transformers import AutoTokenizer

    kwargs = {
        "local_files_only": True,
        "trust_remote_code": bool(golden.get("trust_remote_code", False)),
    }
    if subfolder := golden.get("tokenizer_subfolder"):
        kwargs["subfolder"] = subfolder
    return AutoTokenizer.from_pretrained(str(golden.get("tokenizer_path") or model_path), **kwargs)


def template_kwargs(prompt: Prompt, thinking: dict) -> dict:
    """這個 prompt 要傳給 chat template 的參數（不含 messages）。raw prompt 沒有。"""
    if prompt.kind == "raw":
        return {}
    if prompt.thinking not in thinking:
        raise ConfigError(f"設定檔的 golden.thinking 缺少 {prompt.thinking!r} 模式")
    kwargs = copy.deepcopy(thinking[prompt.thinking])
    if prompt.tools is not None:
        kwargs["tools"] = copy.deepcopy(list(prompt.tools))
    return kwargs


def encode(prompt: Prompt, tokenizer, thinking: dict) -> torch.Tensor:
    """回傳 [1, T] 的 input ids。

    Chat prompt 一律用 tokenize=True：Qwen4 的 tokenizer 把 render 好的字串再 tokenize 一次時，
    得不到相同的 token id（模型 repo 的 README-tokenizer.md）。
    """
    if prompt.kind == "raw":
        return tokenizer(prompt.text, return_tensors="pt")["input_ids"]
    encoded = tokenizer.apply_chat_template(
        copy.deepcopy(list(prompt.messages)),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **template_kwargs(prompt, thinking),
    )
    return encoded["input_ids"]


class Capture:
    """用 forward hook 收集 embed、每層輸出、final（lm_head 的輸入），以及符合 regex 的子模組輸出。

    輸出是 tuple 的模組，每個 tensor 元素都存：第一個用原本的 key，之後的加上 `#1`、`#2`。
    例如 Qwen4 的 attn_hyper_connection 回傳 (mixed_input, hyper_input, injection_weights)。
    """

    def __init__(self, model, module_regex: str | None):
        base = getattr(model, "model", None)
        # layers 之後、lm_head 之前的最後一步：Qwen3.8 是 RMSNorm，Qwen4 是 hyper-connection mixer
        self.final_module = next((n for n in FINAL_MODULES if hasattr(base, n)), None)
        missing = [a for a in ("embed_tokens", "layers") if not hasattr(base, a)]
        if base is None or missing or self.final_module is None:
            raise GoldenError(
                f"{type(model).__name__} 沒有預期的 model.embed_tokens / layers / {FINAL_MODULES} 結構"
            )
        targets = {"embed": base.embed_tokens, "final": getattr(base, self.final_module)}
        for i, layer in enumerate(base.layers):
            targets[f"layer.{i:03d}"] = layer
        self.num_layers = len(base.layers)
        if module_regex:
            pattern = re.compile(module_regex)
            for name, module in model.named_modules():
                if pattern.search(name):
                    targets[f"module.{name}"] = module
        self.active = False
        self.with_modules = False
        self.outputs: dict[str, torch.Tensor] = {}
        self._handles = [m.register_forward_hook(self._hook(k)) for k, m in targets.items()]

    def _hook(self, key: str):
        def fn(_module, _inputs, output):
            if not self.active or (key.startswith("module.") and not self.with_modules):
                return
            items = output if isinstance(output, (tuple, list)) else (output,)
            for index, item in enumerate(items):
                if isinstance(item, torch.Tensor):
                    name = key if index == 0 else f"{key}#{index}"
                    self.outputs[name] = item.detach().to("cpu")

        return fn

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def saved_positions(n_tokens: int, limit: int) -> torch.Tensor:
    """要存哪些位置。超過上限時存前半與後半，避免長 prompt 的 golden 佔掉太多磁碟。"""
    if n_tokens <= limit:
        return torch.arange(n_tokens)
    head = limit // 2
    return torch.cat([torch.arange(head), torch.arange(n_tokens - (limit - head), n_tokens)])


def _select(tensor: torch.Tensor, n_tokens: int, positions: torch.Tensor) -> torch.Tensor:
    """把 [1, T, ...] 取出指定位置，變成 [K, ...]。第二維不是 T 的 tensor 原樣存。"""
    if tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.shape[1] == n_tokens:
        return tensor[0].index_select(0, positions).contiguous()
    return tensor.contiguous()


def _topk(
    lm_head, final: torch.Tensor, k: int, chunk: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """每個位置的 top-k logits。分段過 lm_head，不一次產生整個 [T, vocab]。"""
    device = lm_head.weight.device
    values, indices = [], []
    for start in range(0, final.shape[0], chunk):
        logits = lm_head(final[start : start + chunk].to(device)).float()
        v, i = logits.topk(min(k, logits.shape[-1]), dim=-1)
        values.append(v.cpu())
        indices.append(i.to(torch.int32).cpu())
    return torch.cat(values), torch.cat(indices)


def _input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def _as_list(value) -> list[int]:
    if value is None:
        return []
    return [int(v) for v in value] if isinstance(value, (list, tuple)) else [int(value)]


def greedy_generation_config(model, max_new_tokens: int):
    """純 argmax 的生成設定。

    generate() 會把模型 generation_config.json 裡沒被明確指定的欄位補進來，所以會改變 argmax 結果的
    欄位在這裡全部明確設成中性值。
    """
    from transformers import GenerationConfig

    eos_ids = _as_list(model.generation_config.eos_token_id)
    pad_id = model.generation_config.pad_token_id
    return GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_ids or None,
        pad_token_id=pad_id if pad_id is not None else (eos_ids[0] if eos_ids else None),
        use_cache=True,
    ), eos_ids


@torch.inference_mode()
def run_prompt(
    model,
    tokenizer,
    capture: Capture,
    prompt: Prompt,
    ids: torch.Tensor,
    opts: Options,
    out_dir: Path,
) -> dict:
    started = time.time()
    device = _input_device(model)
    n_tokens = ids.shape[1]

    # 1. 一次完整 forward（不用 cache），收集每層輸出與 logits
    capture.outputs.clear()
    capture.with_modules = n_tokens <= opts.module_max_tokens
    capture.active = True
    try:
        # 只要最後一個位置的 logits；其他位置之後從 final 分段算，省下一整個 [T, vocab] 的記憶體
        logits_last = model(input_ids=ids.to(device), use_cache=False, logits_to_keep=1).logits[
            0, -1
        ]
    finally:
        capture.active = False

    positions = saved_positions(n_tokens, opts.max_saved_positions)
    tensors: dict[str, torch.Tensor] = {
        "input_ids": ids[0].to(torch.int64),
        "positions": positions,
    }
    final = capture.outputs.get("final")  # [1, T, hidden]，還沒挑位置的完整版本
    for key, value in capture.outputs.items():
        tensors[key] = _select(value, n_tokens, positions)
    expected = {"embed", "final"} | {f"layer.{i:03d}" for i in range(capture.num_layers)}
    if missing := sorted(expected - tensors.keys()):
        raise GoldenError(f"hook 沒有收到這些輸出：{missing[:5]}")
    capture.outputs.clear()
    final = final[0]

    tensors["logits_last"] = logits_last.float().cpu()
    tensors["topk_values"], tensors["topk_indices"] = _topk(model.lm_head, final, opts.topk)
    # 分段重算的結果必須和模型自己輸出的一致，否則代表 lm_head 之前還有這裡沒看到的運算
    recomputed = model.lm_head(final[-1:].to(model.lm_head.weight.device)).float().cpu()[0]
    if not torch.equal(recomputed.argmax(), tensors["logits_last"].argmax()) or not torch.allclose(
        recomputed, tensors["logits_last"], rtol=1e-3, atol=1e-3
    ):
        raise GoldenError("lm_head(final) 和模型輸出的 logits 不一致，final 不是 lm_head 的輸入")
    del final

    # 2. Greedy decode。這一段走 cache 路徑（GDN 單步遞迴加 KV cache），和上面的整段 forward 是不同的程式路徑
    generation_config, eos_ids = greedy_generation_config(model, opts.max_new_tokens)
    generated = model.generate(
        input_ids=ids.to(device),
        attention_mask=torch.ones_like(ids).to(device),
        generation_config=generation_config,
    )
    greedy = generated[0, n_tokens:].cpu().to(torch.int64)
    tensors["greedy_ids"] = greedy

    # 3. 把 greedy 結果接回去再做一次整段 forward。HF 自己的兩條路徑如果在這裡就不一致，
    #    「greedy 256 token 完全一致」這條驗收標準在該 prompt 上本來就不穩，要先知道。
    teacher_forced = None
    if greedy.numel():
        full = torch.cat([ids, greedy[None]], dim=1).to(device)
        # 只需要生成那一段的 logits：最後 n+1 個位置，去掉最後一個
        keep = greedy.numel() + 1
        step_logits = (
            model(input_ids=full, use_cache=False, logits_to_keep=keep).logits[0, :-1].float()
        )
        top2 = step_logits.topk(2, dim=-1).values.cpu()
        margins = top2[:, 0] - top2[:, 1]
        mismatch = (step_logits.argmax(-1).cpu() != greedy).nonzero().flatten()
        teacher_forced = {
            "first_mismatch": int(mismatch[0]) if mismatch.numel() else None,
            "mismatches": int(mismatch.numel()),
            "min_margin": float(margins.min()),
            "min_margin_at": int(margins.argmin()),
        }
        del step_logits, full

    # 先寫到暫存檔再改名：中途被終止時不會留下看起來完整、其實被截斷的檔案
    file_name = f"{prompt.id}.safetensors"
    tmp_path = out_dir / f"{file_name}.tmp"
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, out_dir / file_name)
    return {
        "id": prompt.id,
        "status": "ok",
        "kind": prompt.kind,
        "thinking": prompt.thinking,
        "n_tokens": n_tokens,
        "input_ids_sha256": _ids_sha256(ids),
        "file": file_name,
        "file_sha256": sha256_file(out_dir / file_name),
        "saved_positions": int(positions.numel()),
        "modules_captured": capture.with_modules,
        "tensors": {k: tensor_stats(v) for k, v in tensors.items() if v.is_floating_point()},
        "greedy_ids": greedy.tolist(),
        "greedy_text": tokenizer.decode(greedy.tolist(), skip_special_tokens=False),
        "hit_eos": bool(greedy.numel() and int(greedy[-1]) in eos_ids),
        "teacher_forced": teacher_forced,
        "seconds": round(time.time() - started, 2),
    }


def _ids_sha256(ids: torch.Tensor) -> str:
    return sha256_text(",".join(map(str, ids[0].tolist())))


def _package_versions() -> dict:
    out = {}
    for name in (
        "torch",
        "transformers",
        "safetensors",
        "accelerate",
        "tokenizers",
        "tiktoken",
        "kernels",
    ):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _device_summary(model) -> dict:
    device_map = getattr(model, "hf_device_map", None)
    if not device_map:
        return {str(_input_device(model)): "all"}
    counts: dict[str, int] = {}
    for device in device_map.values():
        counts[str(device)] = counts.get(str(device), 0) + 1
    return counts


def _run_fingerprint(
    model_path: Path, dtype: str, opts: Options, golden: dict, model, tokenizer
) -> dict:
    """決定 golden 內容的所有東西。任何一項不同，之前存下來的結果就不能沿用。"""
    here = Path(__file__).parent
    config_path = model_path / "config.json"
    # 每次載入模型只雜湊一次，所有 prompt 共用。分片索引也會改變實際載入的權重。
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise GoldenError("沒有可驗證的 safetensors 權重，無法產生 golden")
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        shards.append(index)
    return {
        "schema": SCHEMA,
        "sources": {name: sha256_file(here / name) for name in _GOLDEN_SOURCES},
        "model_config_sha256": sha256_file(config_path) if config_path.is_file() else None,
        "weights": {p.name: sha256_file(p) for p in shards},
        "dtype": dtype,
        "options": opts.__dict__,
        # 相同裝置設定仍可能因可用記憶體不同而得到另一種 auto 分配。
        "placement": {
            "device_map": golden.get("device_map", "auto"),
            "max_memory": golden.get("max_memory"),
            "cuda_visible_devices": golden.get("cuda_visible_devices"),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "resolved": {
                k: str(v)
                for k, v in (
                    getattr(model, "hf_device_map", None) or _device_summary(model)
                ).items()
            },
        },
        "gdn_impl": golden.get("gdn_impl", "torch"),
        "tokenizer": [
            type(tokenizer).__name__,
            str(golden.get("tokenizer_path") or ""),
            str(golden.get("tokenizer_subfolder") or ""),
        ],
        "model_class": type(model).__name__,
        "generation_defaults": model.generation_config.to_dict(),
        "packages": _package_versions(),
    }


def _prompt_fingerprint(run_fingerprint: dict, prompt: Prompt, thinking: dict, ids) -> str:
    payload = {
        "run": run_fingerprint,
        "prompt": prompt.id,
        "template_kwargs": template_kwargs(prompt, thinking),
        "input_ids_sha256": _ids_sha256(ids),
    }
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str))


def _reusable(entry_path: Path, data_path: Path, fingerprint: str) -> dict | None:
    """之前的結果可以沿用嗎？要狀態是 ok、指紋相同，而且資料檔的雜湊和當時記錄的一樣。"""
    if not (entry_path.is_file() and data_path.is_file()):
        return None
    try:
        previous = json.loads(entry_path.read_text())
    except json.JSONDecodeError:
        return None
    if previous.get("status") != "ok" or previous.get("fingerprint") != fingerprint:
        return None
    if sha256_file(data_path) != previous.get("file_sha256"):
        return None
    return previous


def generate(
    cfg: dict,
    model_name: str,
    dtype: str,
    prompt_ids: list[str] | None = None,
    out_dir: Path | None = None,
    resume: bool = True,
) -> dict:
    """產生一個（模型、dtype）組合的 golden，回傳 manifest。單一 prompt 失敗不會中斷其他 prompt。"""
    if dtype not in DTYPES:
        raise ConfigError(f"dtype 只能是 {sorted(DTYPES)}，收到 {dtype!r}")
    model_cfg = model_config(cfg, model_name)
    golden = model_cfg.get("golden", {})
    opts = Options.from_config(golden)
    thinking = golden.get("thinking", {})
    model_path = Path(model_cfg["path"])
    out_dir = out_dir or Path(cfg["run"]["work_dir"]) / "golden" / model_name / dtype
    out_dir.mkdir(parents=True, exist_ok=True)
    # 這一輪還沒跑完之前不留舊的 manifest，免得失敗時被誤認成這一輪的結果
    (out_dir / "manifest.json").unlink(missing_ok=True)
    # 設定檔的 golden.prompts 可以只跑一部分；正式的 golden 不要設，要跑完整的 20 個
    prompts = select(prompt_ids or golden.get("prompts"))

    started = time.time()
    gdn_impl = golden.get("gdn_impl", "torch")
    kernels = use_reference_kernels(gdn_impl)
    tokenizer = load_tokenizer(model_path, golden)
    model, loading = load_model(model_path, dtype, golden, gdn_impl)
    capture = Capture(model, opts.module_regex)
    run_fingerprint = _run_fingerprint(model_path, dtype, opts, golden, model, tokenizer)
    meta = {
        "schema": SCHEMA,
        "model": model_name,
        "model_path": str(model_path),
        "config_sha256": run_fingerprint["model_config_sha256"],
        "weights_sha256": run_fingerprint["weights"],
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "num_layers": capture.num_layers,
        "final_module": capture.final_module,
        "dtype": dtype,
        "devices": _device_summary(model),
        "placement": run_fingerprint["placement"],
        "kernels": kernels,
        "loading": loading,
        "generation_defaults": run_fingerprint["generation_defaults"],
        "packages": run_fingerprint["packages"],
        "version": read_version(),
        "options": opts.__dict__,
    }

    entries = []
    for prompt in prompts:
        entry_path = out_dir / f"{prompt.id}.json"
        data_path = out_dir / f"{prompt.id}.safetensors"
        try:
            ids = encode(prompt, tokenizer, thinking)
            fingerprint = _prompt_fingerprint(run_fingerprint, prompt, thinking, ids)
            previous = _reusable(entry_path, data_path, fingerprint) if resume else None
            if previous is not None:
                entries.append(previous | {"resumed": True})
                print(f"[golden] {prompt.id}: 已存在且指紋相同，沿用", flush=True)
                continue
            # 開始重算之前先刪掉舊的紀錄，中途被終止時才不會留下「舊紀錄配新資料」
            entry_path.unlink(missing_ok=True)
            entry = run_prompt(model, tokenizer, capture, prompt, ids, opts, out_dir)
            entry |= {"fingerprint": fingerprint, "resumed": False}
            print(
                f"[golden] {prompt.id}: {entry['n_tokens']} tokens，{entry['seconds']} 秒",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 單項失敗不中斷，全部跑完再出報告
            entry = {
                "id": prompt.id,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
            }
            print(f"[golden] {prompt.id}: 失敗 {entry['error']}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        entry_path.write_text(json.dumps(entry, ensure_ascii=False, indent=1))
        entries.append(entry)
    capture.close()

    manifest = meta | {"seconds": round(time.time() - started, 1), "prompts": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest


_SUMMARY_KEYS = (
    "id",
    "status",
    "n_tokens",
    "input_ids_sha256",
    "file_sha256",
    "fingerprint",
    "resumed",
    "saved_positions",
    "modules_captured",
    "greedy_ids",
    "greedy_text",
    "hit_eos",
    "teacher_forced",
    "seconds",
)


def summarize(manifest: dict) -> dict:
    """給報告用的精簡版：不含每個子模組的統計，只留每層輸出與 greedy 結果。"""
    prompts = []
    for entry in manifest["prompts"]:
        if entry.get("status") != "ok":
            prompts.append({k: entry.get(k) for k in ("id", "status", "error", "traceback")})
            continue
        stats = {k: v for k, v in entry["tensors"].items() if not k.startswith("module.")}
        prompts.append(
            {k: entry.get(k) for k in _SUMMARY_KEYS}
            | {
                "tensors": stats,
                "nonfinite": sum(v["nan"] + v["inf"] for v in entry["tensors"].values()),
            }
        )
    return {k: v for k, v in manifest.items() if k != "prompts"} | {"prompts": prompts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.golden", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="設定檔 [models.<name>] 的 name")
    parser.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    parser.add_argument("--prompts", help="只跑這些 prompt id（逗號分隔），預設全部 20 個")
    parser.add_argument("--out", help="輸出目錄，預設 <work_dir>/golden/<model>/<dtype>")
    parser.add_argument("--no-resume", action="store_true", help="指紋相同的 prompt 也重跑")
    args = parser.parse_args(argv)
    try:
        manifest = generate(
            load_config(args.config),
            args.model,
            args.dtype,
            prompt_ids=args.prompts.split(",") if args.prompts else None,
            out_dir=Path(args.out) if args.out else None,
            resume=not args.no_resume,
        )
    except (ConfigError, GoldenError) as exc:
        print(f"[golden] 中止：{exc}", file=sys.stderr)
        return 2
    failed = [e["id"] for e in manifest["prompts"] if e.get("status") != "ok"]
    print(
        f"[golden] 完成：{len(manifest['prompts']) - len(failed)} 成功，{len(failed)} 失敗 {failed}"
    )
    return EXIT_PROMPT_FAILED if failed else 0
