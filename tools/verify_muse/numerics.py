"""Offline Muse 30B BF16 numerical gates for one A100. Run the stages sequentially.

Reference: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py.
Use the complete HF conditional generator, including its media-ID handling.
Capture each prefill layer on CPU and project only the last position, avoiding a
full [prompt, 202048] logits tensor. The engine compares each layer as produced.
"""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import MuseGlimmerForConditionalGeneration

from engine.cache.muse import MuseCacheManager
from engine.core.sequence import Batch, Sequence
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tools.common.version import sha256_file
from tools.golden.muse_prompts import CASE_IDS, LONG_IDS, MUSE_SHA256, muse_cases
from tools.muse_preflight import MANIFEST_SHA256, REVISION

_ONE = "raw_one_word"
_ORDER = (_ONE, *(name for name in CASE_IDS if name != _ONE))
_LIMIT = 256
_TOL = 1e-2
_STOPS = (200001, 200008)


def _layers(count):
    return ["embed", *(f"layer.{i}" for i in range(count)), "final", "logits"]


def _pick(logits):
    scores = logits.float()
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite Muse logits")
    return int(scores.argmax())


@torch.inference_mode()
def _hf_case(model, ids, stops, path):
    text = model.model.language_model
    modules = {"embed": text.embed_tokens}
    modules.update({f"layer.{i}": layer for i, layer in enumerate(text.layers)})
    modules["final"] = text.norm
    tensors = {"input_ids": torch.tensor(ids, dtype=torch.long)}

    def hook(name):
        def capture(_module, _args, output):
            state = output[0].cpu().contiguous()
            if state.dtype != torch.bfloat16 or not torch.isfinite(state).all():
                raise ValueError(f"invalid BF16 activation: {name}")
            tensors[name] = state

        return capture

    with ExitStack() as stack:
        for name, module in modules.items():
            stack.callback(module.register_forward_hook(hook(name)).remove)
        out = model(
            input_ids=tensors["input_ids"][None].to(model.device), use_cache=True, logits_to_keep=1
        )
    if not modules.keys() <= tensors.keys():
        raise ValueError("missing HF layer outputs")
    tensors["logits"] = out.logits[0].cpu()
    outputs, margins = [], []
    for step in range(_LIMIT):
        logits = out.logits[0, -1]
        token = _pick(logits)
        outputs.append(token)
        top = logits.float().topk(2).values
        margins.append(top[0] - top[1])
        if token in stops or step + 1 == _LIMIT:
            break
        out = model(
            input_ids=torch.tensor([[token]], device=model.device),
            cache=out.cache,
            use_cache=True,
            logits_to_keep=1,
        )
    tensors["output_ids"] = torch.tensor(outputs)
    tensors["margins"] = torch.stack(margins).cpu()
    save_file(tensors, path)
    return {
        "passed": True,
        "sha256": sha256_file(path),
        "prompt_tokens": len(ids),
        "output_ids": outputs,
        "min_top2_margin": tensors["margins"].min().item(),
    }


def _error(actual, expected):
    if (
        actual.shape != expected.shape
        or actual.dtype != torch.bfloat16
        or expected.dtype != torch.bfloat16
    ):
        raise ValueError("invalid BF16 activation shape or dtype")
    ref = expected.float()
    delta = actual.cpu().float() - ref
    rel = (delta.norm() / ref.norm().clamp_min(1e-12)).item()
    rows = delta.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)
    peak, pos = rows.max(0)
    if not math.isfinite(rel) or not math.isfinite(peak.item()):
        raise ValueError("non-finite Muse activation error")
    return {
        "relative_l2": rel,
        "max_position_l2": peak.item(),
        "worst_position": pos.item(),
        "max_abs": delta.abs().max().item(),
    }


class _CompareLayers(dict):
    """Consume captures at assignment time; never retain 52 full GPU tensors."""

    def __init__(self, source):
        super().__init__()
        self.source = source

    def __setitem__(self, name, value):
        if name in self:
            raise ValueError(f"duplicate layer: {name}")
        super().__setitem__(name, _error(value, self.source.get_tensor(name)))


@torch.inference_mode()
def _engine_case(model, ids, path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"HF reference digest mismatch: {path.name}")
    names = _layers(model.cfg.num_hidden_layers)
    stops = model.eos_token_ids
    with safe_open(path, framework="pt", device="cpu") as data:
        if set(data.keys()) != {*names, "input_ids", "output_ids", "margins"}:
            raise ValueError("incorrect HF capture inventory")
        inputs, outputs, margins = (
            data.get_tensor(k) for k in ("input_ids", "output_ids", "margins")
        )
        expected = outputs.tolist()
        if (
            inputs.dtype != torch.long
            or inputs.tolist() != ids
            or outputs.dtype != torch.long
            or outputs.ndim != 1
            or not 1 <= len(expected) <= _LIMIT
            or any(not 0 <= t < model.cfg.vocab_size for t in expected)
            or any(t in stops for t in expected[:-1])
            or (len(expected) < _LIMIT and expected[-1] not in stops)
            or margins.shape != outputs.shape
            or margins.dtype != torch.float32
            or not torch.isfinite(margins).all()
            or (margins < 0).any()
            or int(data.get_tensor("logits").argmax()) != expected[0]
        ):
            raise ValueError("invalid HF input, output or stop condition")
        errors = _CompareLayers(data)
        seq = Sequence(ids)
        cm = MuseCacheManager(model.cache_spec, (len(ids) + _LIMIT + 63) // 64, 64, 1, model.device)
        mismatch = None
        for step in range(_LIMIT):
            cm.allocate(seq, seq.num_uncomputed)
            batch = Batch.from_seqs([seq], is_prefill=step == 0, device=model.device)
            hidden = model.forward(batch, cm.view(batch), capture=errors if step == 0 else None)
            logits = model.logits(hidden)
            if step == 0:
                errors["logits"] = logits
                if list(errors) != names:
                    raise ValueError("incomplete engine capture")
            token = _pick(logits[0])
            if mismatch is None and (step >= len(expected) or token != expected[step]):
                target = expected[step] if step < len(expected) else None
                mismatch = {
                    "step": step,
                    "actual": token,
                    "expected": target,
                    "actual_score": logits[0, token].item(),
                    "expected_score": logits[0, target].item() if target is not None else None,
                    "hf_top2_margin": margins[step].item() if target is not None else None,
                }
            seq.num_computed = seq.num_tokens
            seq.output_ids.append(token)
            if token in stops:
                break
        cm.free(seq)
        cm.check_idle()
    failed = next((k for k in names if errors[k]["relative_l2"] >= _TOL), None)
    exact = expected == seq.output_ids
    return {
        "passed": failed is None and exact,
        "prompt_tokens": len(ids),
        "output_ids": seq.output_ids,
        "greedy_match": exact,
        "first_token_diff": mismatch,
        "first_failed_layer": failed,
        "layers": dict(errors),
    }


def _summary(records):
    good = [name for name in _ORDER if records[name]["passed"]]
    crossed = all(name in good and records[name]["prompt_tokens"] > 2048 for name in LONG_IDS)
    return {
        "passed": len(good) == 20 and crossed,
        "same": len(good),
        "total": len(_ORDER),
        "one_passed": _ONE in good,
        "cross_window_passed": crossed,
        "cases": records,
    }


def reference(model_dir: Path, work: Path) -> dict:
    """Produce the HF oracle. No model instance escapes this stage."""
    cases = muse_cases(model_dir)
    root = work / "reference"
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    manifest.write_text('{"complete": false}\n')
    model, info = MuseGlimmerForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        use_kernels=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda:0"},
        output_loading_info=True,
    )
    if (
        any(info.values())
        or model.config.text_config.num_hidden_layers != 52
        or tuple(model.generation_config.eos_token_id) != _STOPS
        or any(
            p.device != torch.device("cuda:0") or p.dtype != torch.bfloat16
            for p in model.parameters()
        )
    ):
        raise ValueError("incomplete, misplaced or incompatible HF Muse 30B weights")
    model.eval()
    records = {}
    for name in _ORDER:
        records[name] = _hf_case(model, cases[name], _STOPS, root / f"{name}.safetensors")
    manifest.write_text(
        json.dumps(
            {
                "complete": True,
                "revision": REVISION,
                "snapshot": MANIFEST_SHA256,
                "prompts": MUSE_SHA256,
                "files": {k: v["sha256"] for k, v in records.items()},
            },
            indent=2,
        )
        + "\n"
    )
    return _summary(records) | {"manifest_sha256": sha256_file(manifest)}


def compare(model_dir: Path, work: Path) -> dict:
    """Rebuild all input IDs and compare independent autoregressive output, without teacher forcing."""
    cases = muse_cases(model_dir)
    root = work / "reference"
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("complete") is not True
        or manifest.get("revision") != REVISION
        or manifest.get("snapshot") != MANIFEST_SHA256
        or manifest.get("prompts") != MUSE_SHA256
        or tuple(manifest.get("files", {})) != _ORDER
    ):
        raise ValueError("incomplete or incompatible Muse reference")
    model = MuseForCausalLM(load_muse(model_dir, dtype=torch.bfloat16, device="cuda:0"))
    if model.cfg.num_hidden_layers != 52 or model.eos_token_ids != _STOPS:
        raise ValueError("expected Muse 30B engine")
    records = {}
    for name in _ORDER:
        records[name] = _engine_case(
            model, cases[name], root / f"{name}.safetensors", manifest["files"][name]
        )
    return _summary(records)
