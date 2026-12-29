"""M4-B 單程序離線診斷。保留排程、批次和 cache，只在選定的運算內按請求切分。"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.frontend.tokenizer import Tokenizer
from engine.loader.safetensors import load_qwen3_8
from tools.common.config import load_config, model_config
from tools.golden.prompts import PROMPTS
from tools.layerdiff.diff import encode_prompt


def _scores(row):
    """先依實際 greedy 規則選，再找次高分。topk 對同分的排序未必等於 argmax。"""
    winner = int(row.argmax())
    scores = row.float().clone()
    scores[winner] = -torch.inf
    second = int(scores.argmax())
    return [[winner, float(row[winner])], [second, float(row[second])]]


def _lengths(count, sizes):
    # hidden 與 Q/K 沿 token 維切，gated norm 攤平了 head，final norm 只留下每條最後一列。
    if count == len(sizes):
        return [1] * count
    scale, remainder = divmod(count, sum(sizes))
    if remainder or not scale:
        raise ValueError("運算列數與批次不相符")
    return [size * scale for size in sizes]


@contextmanager
def _controls(model, mode, labels, trace):
    """只供獨立 CLI 使用。forward 結束即還原，輸出詞表投影不在攔截範圍內。"""
    forward = model.forward
    linear = F.linear
    norm = model.K.rms_norm
    gated = model.K.rms_norm_gated
    names = {id(p): n.removesuffix(".weight") for n, p in model.named_parameters()}

    def wrapped(batch, cache):
        if not batch.is_prefill and mode != "all_steps":
            return forward(batch, cache)
        sizes = batch.cu_seqlens.diff().tolist()
        if len(sizes) == 1:
            return forward(batch, cache)
        keys = [labels[id(seq)] for seq in batch.seqs]
        probe = mode == "batch"

        def apply(op, kind, x, w, *args, gate=None):
            if not probe and mode not in (kind, "both", "all_steps"):
                return op(x, w, *args) if gate is None else op(x, gate, w, *args)

            # 自同一份輸入切片重算，控制前面各層的誤差。只保存每類運算最先不相等的例子。
            def call(t, g):
                return op(t, w, *args) if g is None else op(t, g, w, *args)

            whole = call(x, gate) if probe else None
            if probe and all(kind in trace[key] for key in keys):
                return whole
            cuts = _lengths(x.size(0), sizes)
            pieces = []
            start = 0
            for key, n in zip(keys, cuts, strict=True):
                part = slice(start, start + n)
                start += n
                if probe and kind in trace[key]:
                    continue
                single = call(x[part], None if gate is None else gate[part])
                if not probe:
                    pieces.append(single)
                    continue
                delta = (whole[part].float() - single.float()).abs()
                if changed := int(torch.count_nonzero(delta)):
                    trace[key][kind] = {
                        "op": names[id(w)],
                        "rows": int(x.shape[0]),
                        "solo_rows": n,
                        "changed": changed,
                        "values": delta.numel(),
                        "max_abs": float(delta.max()),
                    }
            return whole if probe else torch.cat(pieces)

        def project(x, w):
            return apply(linear, "linear", x, w)

        def normalize(x, w, eps):
            return apply(norm, "norm", x, w, eps)

        def gated_norm(x, gate, w, eps):
            return apply(gated, "norm", x, w, eps, gate=gate)

        with (
            patch.object(F, "linear", project),
            patch.object(model.K, "rms_norm", normalize),
            patch.object(model.K, "rms_norm_gated", gated_norm),
        ):
            return forward(batch, cache)

    with patch.object(model, "forward", wrapped):
        yield


def _run(model, prompts, steps, mode):
    max_len = max(map(len, prompts.values())) + steps + 1
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=8 * ((max_len + 15) // 16),
            scheduler=SchedulerConfig(
                max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=max_len
            ),
        ),
    )
    params = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True)
    seqs = {key: engine.add_request(ids, params) for key, ids in prompts.items()}
    labels = {id(seq): key for key, seq in seqs.items()}
    trace = {key: {} for key in seqs}
    scores = {key: [] for key in seqs}
    sampler = engine.sampler

    def observe(logits, batch):
        tokens = sampler(logits, batch)
        for seq, row, token in zip(batch, logits, tokens, strict=True):
            ranked = _scores(row)
            if ranked[0][0] != token:
                raise RuntimeError("greedy token 與實際取樣不符")
            scores[labels[id(seq)]].append(ranked)
        return tokens

    with patch.object(engine, "sampler", observe), _controls(model, mode, labels, trace):
        while engine.has_unfinished():
            engine.step()
            if not engine.last_step_ran:
                raise RuntimeError("排程停滯")
    engine.cache.check_idle()
    for key, seq in seqs.items():
        if (
            seq.error is not None
            or seq.finish_reason != "length"
            or seq.num_preemptions
            or len(scores[key]) != steps
        ):
            raise RuntimeError(f"{key} 未正常完成或曾被搶占") from seq.error
    return scores, trace


def _difference(a, b):
    for i, (solo, mixed) in enumerate(zip(a, b, strict=True), 1):
        if solo[0][0] != mixed[0][0]:
            return {"step": i, "solo": solo, "mixed": mixed}
    return None


def diagnose(model, prompts, steps):
    if len(prompts) < 2 or steps < 1:
        raise ValueError("需要至少兩筆請求和一個輸出 token")
    solo = {}
    for key, ids in prompts.items():
        scores = []
        tokens = greedy(
            model,
            ids,
            steps,
            stop_at_eos=False,
            on_logits=lambda x, out=scores: out.append(_scores(x)),
        )
        if len(tokens) != steps or tokens != [top[0][0] for top in scores]:
            raise RuntimeError("單筆結果與分數不符")
        solo[key] = scores
    results = {}
    for mode in ("batch", "linear", "norm", "both", "all_steps"):
        batch, trace = _run(model, prompts, steps, mode)
        if mode == "batch":
            prefill = trace
        results[mode] = {
            key: diff for key in prompts if (diff := _difference(solo[key], batch[key]))
        }
    return {
        "lengths": {k: len(x) for k, x in prompts.items()},
        "steps": steps,
        "prefill": prefill,
        "differences": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="原始混批與單筆有分歧時回傳 1")
    parser.add_argument("--suite", choices=("mini", "m2"), default="mini")
    args = parser.parse_args(argv)
    if not args.model_dir.is_dir() or not torch.cuda.is_available():
        parser.error("需要本機模型目錄與 CUDA")
    model, _ = load_qwen3_8(args.model_dir, torch.bfloat16, "cuda", prefer=("reference",))
    if args.suite == "mini":
        prompts = {"target": [101], "peer": [101] * 32}
        steps = 2
    else:
        tok = Tokenizer(str(args.model_dir))
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/proxy.qwen3_5_0_8b.toml")
        thinking = model_config(cfg, "qwen3_5_0_8b")["golden"]["thinking"]
        prompts = {p.id: x for p in PROMPTS if len(x := encode_prompt(tok, p, thinking)) <= 1024}
        steps = 64
    report = diagnose(model, prompts, steps)
    report.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, suite=args.suite)
    print(json.dumps(report, allow_nan=False))
    return int(args.check and bool(report["differences"]["batch"]))


if __name__ == "__main__":
    raise SystemExit(main())
