"""M5-A offline inventory. Never loads weights or runs model repository Python.

Sources: deepseek-ai/DeepSeek-V4.1-Flash-1214 at REVISION, config.json,
inference/{config.json,model.py} (Linear, ParallelEngramEmbedding, Compressor,
Indexer, Attention, Expert), chat_template.jinja and encoding/tests 1–4.
The cache estimate covers selected backbone buffers only, before sharding.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.accept.preflight import check_weights
from tools.common.config import load_config, model_config
from tools.common.version import sha256_file

MODEL = "deepseek_v41_flash_1214"
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
MANIFEST_SHA256 = "bc8e6999dbf4e013e7086114d3f193262ae3dc0e2156843d0eddf2e5f524f070"


def verify_files(root: Path, manifest: Path) -> set[str]:
    """Pin the list itself before using any paths or loading a tokenizer."""
    if sha256_file(manifest) != MANIFEST_SHA256:
        raise ValueError("unexpected DeepSeek manifest")
    shards = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ")
        if name.endswith(".safetensors"):
            shards.add(name)
        elif sha256_file(root / name) != digest:
            raise ValueError(f"revision mismatch: {name}")
    return shards


def inventory(index: dict, shards: set[str], text: dict) -> dict:
    weights = index["weight_map"]
    if set(weights.values()) != shards:
        raise ValueError("shards differ from the pinned release")
    groups = Counter()
    scales = 0
    for name in weights:
        groups[name.split(".")[0]] += 1
        if name.endswith(".scale"):
            scales += 1
            if name.removesuffix(".scale") + ".weight" not in weights:
                raise ValueError(f"orphan scale: {name}")
    for layer in range(text["num_hidden_layers"]):
        for expert in range(text["n_routed_experts"]):
            for projection in ("w1", "w2", "w3"):
                stem = f"layers.{layer}.ffn.experts.{expert}.{projection}"
                if stem + ".weight" not in weights or stem + ".scale" not in weights:
                    raise ValueError(f"incomplete expert: {stem}")
    return dict(
        shards=len(shards),
        tensors=len(weights),
        by_prefix=dict(groups),
        scale_tensors=scales,
        full_checkpoint_payload_bytes=index["metadata"]["total_size"],
    )


def estimate(text: dict, context: int, batch: int) -> dict:
    """Logical bytes, ignoring rank padding/replication, workspace and non-backbone layers."""
    if not 1 <= context <= text["max_position_embeddings"] or batch < 1:
        raise ValueError("context out of range or nonpositive batch size")
    layers = text["num_hidden_layers"]
    ratios = text["compress_ratios"]
    sources = text["kv_source_layer_ids"]
    head = text["head_dim"]
    # Only KV producers own compressed storage and index keys. Other layers reuse them.
    positions = sum(context // ratios[i] for i in sources)
    tail = sum(ratios[i] for i in sources if ratios[i] > 1)
    state = dict(
        window_bf16=batch * layers * text["sliding_window"] * head * 2,
        compressed_bf16=batch * positions * head * 2,
        index_keys_bf16=batch * positions * text["index_head_dim"] * 2,
        kv_and_score_tail_fp32=batch * tail * head * 2 * 4,
    )
    # All routed experts must be accounted for, even when a token uses only six.
    expert_values = (
        layers * text["n_routed_experts"] * 3 * text["hidden_size"] * text["moe_intermediate_size"]
    )
    table_values = sum(text["engram_num_embeddings"]) * text["engram_head_dim"]
    weights = dict(
        experts_fp4=expert_values // 2,
        expert_scales=expert_values // 32,
        engram_fp8=table_values,
        engram_scales=table_values // 32,
    )
    return dict(
        context=context,
        batch=batch,
        selected_weight_bytes=weights,
        selected_weight_total=sum(weights.values()),
        selected_state_bytes=state,
        selected_state_total=sum(state.values()),
    )


def reference_case(tokenizer, case: dict | list, expected: str) -> int:
    """Adapt the release's JSON tool arguments to the template's dict interface."""
    options = case if isinstance(case, dict) else {"messages": case}
    messages = options["messages"]
    for message in messages:
        for call in message.get("tool_calls", []):
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("expected an object for tool arguments")
    kwargs = dict(
        thinking_mode=options.get("thinking_mode", "chat"),
        tools=options.get("tools"),
        add_generation_prompt=False,
    )
    actual = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    if actual != expected:
        raise ValueError("prompt differs from reference")
    ids = tokenizer.encode(actual, add_special_tokens=False)
    if not ids or tokenizer.decode(ids, skip_special_tokens=False) != expected:
        raise ValueError("tokenizer round-trip mismatch")
    return len(ids)


def check_text(root: Path, cfg: dict) -> dict:
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(root), local_files_only=True)
    if (len(tokenizer), tokenizer.bos_token_id, tokenizer.eos_token_id) != (
        cfg["text_config"]["vocab_size"],
        cfg["bos_token_id"],
        cfg["eos_token_id"],
    ):
        raise ValueError("vocabulary or special token mismatch")
    cases = {}
    for i in range(1, 5):
        folder = root / "encoding/tests"
        data = json.loads((folder / f"test_input_{i}.json").read_text())
        expected = (folder / f"test_output_{i}.txt").read_text()
        try:
            cases[str(i)] = reference_case(tokenizer, data, expected)
        except ValueError as exc:
            raise ValueError(f"encoding case {i}: {exc}") from exc
    return dict(
        reference_prompt_tokens=cases,
        vocabulary=len(tokenizer),
        tokenizer_pad_id=tokenizer.pad_token_id,
        model_pad_id=cfg["pad_token_id"],
        padding_agrees=tokenizer.pad_token_id == cfg["pad_token_id"],
    )


def inspect_release(config: dict, context: int, batch: int, verify_weights: bool) -> dict:
    model = model_config(config, MODEL)
    if model["served_name"] != REPO or model.get("revision") != REVISION:
        raise ValueError("expected the pinned DeepSeek V4.1 Flash 1214 release")
    root = Path(model["path"])
    shards = verify_files(root, Path(model["expected_sha256_file"]))
    cfg = json.loads((root / "config.json").read_text())
    text = cfg["text_config"]
    ref = json.loads((root / "inference/config.json").read_text())
    for field, alias in (
        ("num_hidden_layers", "n_layers"),
        ("compress_ratios", "compress_ratios"),
        ("kv_source_layer_ids", "kv_source_layers"),
        ("index_source_layer_ids", "index_source_layers"),
        ("num_experts_per_tok", "n_activated_experts"),
        ("n_routed_experts", "n_routed_experts"),
    ):
        if text[field] != ref[alias]:
            raise ValueError(f"config and inference reference disagree: {field}")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    report = dict(
        model=REPO,
        revision=REVISION,
        model_type=text["model_type"],
        layers=text["num_hidden_layers"],
        experts=text["n_routed_experts"],
        experts_per_token=text["num_experts_per_tok"],
        quantization=cfg["quantization_config"],
        inventory=inventory(index, shards, text),
        estimate=estimate(text, context, batch),
        text=check_text(root, cfg),
        weights_verified=False,
        inference_verified=False,
    )
    present = {p.name for p in root.glob("*.safetensors") if p.is_file()}
    report["local_shards"] = dict(
        present=len(present & shards),
        missing=sorted(shards - present),
        extra=sorted(present - shards),
    )
    if verify_weights:
        if shards != present:
            raise ValueError(
                f"incomplete or unexpected weight set: {len(shards - present)} missing, {len(present - shards)} extra"
            )
        status, details = check_weights(MODEL, model, Path(config["run"]["work_dir"]), True)
        if status != "pass":
            raise ValueError(
                f"weight verification failed: {details.get('mismatched', details.get('error'))}"
            )
        report["weights_verified"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--verify-weights", action="store_true", help="require all 48 shards and verify SHA-256"
    )
    args = parser.parse_args()
    try:
        result = inspect_release(
            load_config(args.config), args.context, args.batch_size, args.verify_weights
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
