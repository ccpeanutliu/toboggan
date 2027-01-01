"""Offline Muse Glimmer 1.5 snapshot check, with no downloads or inference.

Source: meta-models/Muse-Glimmer-1.5-30B at REVISION. configs/muse.sha256
covers the release's JSON/Jinja inputs and all 12 LFS SHA-256 object IDs.
Shape reference: transformers 5.27.0 models/muse_glimmer/modeling_muse_glimmer.py.
"""

import argparse
import json
from math import prod
from pathlib import Path

from jinja2.exceptions import TemplateError
from safetensors import SafetensorError, safe_open

from tools.common.version import REPO_ROOT, sha256_file
from tools.muse_inputs import probe_inputs

REPO = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
MANIFEST = REPO_ROOT / "configs/muse.sha256"
MANIFEST_SHA256 = "c6bf298f7bccbeea739951b30438f7e56035ea761330ded73bfe708d9945cd93"


def verify_metadata(root: Path) -> dict[str, str]:
    """Check all small inputs before using any of them. Return expected shard hashes."""
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise ValueError("unexpected Muse manifest")
    shards = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split("  ")
        if name.endswith(".safetensors"):
            shards[name] = digest
        elif sha256_file(root / name) != digest:
            raise ValueError(f"revision mismatch: {name}")
    # Transformers can read these auxiliary files even with local_files_only=True.
    for name in ("added_tokens.json", "special_tokens_map.json", "chat_templates"):
        if (root / name).exists():
            raise ValueError(f"unexpected tokenizer input: {name}")
    return shards


def _reference_shapes(root: Path) -> dict[str, tuple[int, ...]]:
    """Instantiate only HF's tensor descriptions. Never allocate the 30B parameters."""
    import torch
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    config = MuseGlimmerConfig.from_json_file(str(root / "config.json"))
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(config)
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


def _check_shard(path: Path, digest: str, expected: dict[str, tuple[int, ...]]) -> None:
    if sha256_file(path) != digest:
        raise ValueError(f"revision mismatch: {path.name}")
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != expected.keys():
            raise ValueError(f"{path.name}: tensor names differ from index")
        for name, shape in expected.items():
            tensor = f.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "BF16":
                raise ValueError(f"{path.name}: expected BF16 {shape} for {name}")


def inspect_release(root: Path, *, metadata_only: bool = False) -> dict:
    """Require matching weights unless explicitly inspecting metadata alone."""
    shards = verify_metadata(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    if set(mapping.values()) != shards.keys():
        raise ValueError("index shards differ from pinned manifest")
    shapes = _reference_shapes(root)
    if shapes.keys() != mapping.keys():
        raise ValueError("index tensors differ from HF reference")
    sizes = {k: prod(v) * 2 for k, v in shapes.items()}
    if sum(sizes.values()) != index["metadata"]["total_size"]:
        raise ValueError("BF16 reference size differs from index")
    inputs = probe_inputs(root)
    present = {p.name for p in root.glob("*.safetensors") if p.is_file()}
    missing = sorted(shards.keys() - present)
    extra = sorted(present - shards.keys())
    if not metadata_only:
        if missing or extra:
            raise ValueError(
                f"incomplete or unexpected weights: {len(missing)} missing, {len(extra)} extra"
            )
        for name, digest in shards.items():
            expected = {key: shapes[key] for key, filename in mapping.items() if filename == name}
            _check_shard(root / name, digest, expected)

    text_keys = [k for k in shapes if k.startswith(("model.language_model.", "lm_head."))]
    return dict(
        model=REPO,
        revision=REVISION,
        manifest_sha256=MANIFEST_SHA256,
        shards=len(shards),
        missing=missing,
        extra=extra,
        tensors=len(shapes),
        text_tensors=len(text_keys),
        bf16_bytes=sum(sizes.values()),
        text_bf16_bytes=sum(sizes[k] for k in text_keys),
        inputs=inputs,
        weights_verified=not metadata_only,
        inference_verified=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="skip physical weight checks")
    parser.add_argument(
        "--output", type=Path, help="also save the JSON report outside the snapshot"
    )
    args = parser.parse_args()
    try:
        if args.output and args.output.resolve().is_relative_to(args.model_dir.resolve()):
            raise ValueError("--output must be outside the model directory")
        report = inspect_release(args.model_dir, metadata_only=args.metadata_only)
        data = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(data + "\n")
    except (OSError, ValueError, SafetensorError, TemplateError) as exc:
        parser.error(str(exc))
    print(data)


if __name__ == "__main__":
    main()
