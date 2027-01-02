"""Offline block-weight reader. No model code or implicit dtype conversion.

Format references: Transformers 5.27.0 integrations/finegrained_fp8.py
(_dequantize_fp8_weight), DeepSeek-V4.1-Flash-1214 revision 8108c1f
inference/model.py (Linear). The caller identifies the scale key, its
encoding and the tile size. Both formats store a multiplier on decode.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open


def _unique(items):
    mapping = {}
    for key, value in items:
        if key in mapping:
            raise ValueError(f"duplicate index key: {key}")
        mapping[key] = value
    return mapping


def _read_pair(root: Path, weight: str, scale: str, dtypes: tuple[str, str]) -> tuple:
    """Check the full shard inventory and requested headers before reading either tensor."""
    if not weight or not scale or weight == scale:
        raise ValueError("provide distinct weight and scale keys")
    files = {f.name for f in root.glob("*.safetensors")}
    index = root / "model.safetensors.index.json"
    mapping = None
    if index.is_file():
        raw = json.loads(index.read_text(), object_pairs_hook=_unique)
        mapping = raw.get("weight_map") if isinstance(raw, dict) else None
        if (
            not isinstance(mapping, dict)
            or not mapping
            or not all(isinstance(name, str) for name in mapping.values())
            or set(mapping.values()) != files
        ):
            raise ValueError("invalid index or missing/extra shards")
    elif files != {"model.safetensors"}:
        raise ValueError("a sharded checkpoint requires an index")
    sources = {}
    for name in sorted(files):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected local regular shard")
        with safe_open(path, framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
            if mapping is not None and keys != {k for k, v in mapping.items() if v == name}:
                raise ValueError("index and shard keys disagree")
            for key, dtype in zip((weight, scale), dtypes, strict=True):
                if key in keys:
                    header = shard.get_slice(key)
                    if header.get_dtype() != dtype or len(header.get_shape()) != 2:
                        raise ValueError(f"unexpected header for {key}")
                    sources[key] = path
    if len(sources) != 2:
        raise ValueError("missing weight or scale")
    tensors = []
    for key in (weight, scale):
        with safe_open(sources[key], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(key))
    return tuple(tensors)


def _tile(block_size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(block_size, tuple)
        or len(block_size) != 2
        or any(type(n) is not int or not 0 < n <= 2**31 - 1 for n in block_size)
    ):
        raise ValueError("expected two positive block dimensions")
    return block_size


def _cast(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("expected a floating output dtype")
    decoded = values.to(dtype)
    if not torch.isfinite(decoded).all():
        raise ValueError("nonfinite dequantized weight")
    return decoded


@dataclass(frozen=True)
class FP8Weight:
    data: torch.Tensor
    scale: torch.Tensor
    block_size: tuple[int, int]

    def __post_init__(self):
        br, bc = _tile(self.block_size)
        if self.data.dtype != torch.float8_e4m3fn or self.data.ndim != 2 or not self.data.numel():
            raise ValueError("expected a nonempty E4M3FN matrix")
        m, n = self.data.shape
        if (
            self.scale.dtype not in (torch.float32, torch.float8_e8m0fnu)
            or self.scale.device != self.data.device
            or self.scale.shape != ((m + br - 1) // br, (n + bc - 1) // bc)
        ):
            raise ValueError("invalid scale dtype, device or grid")
        s = self.scale.float()
        if (
            not torch.isfinite(s).all()
            or not (s > 0).all()
            or not torch.isfinite(self.data.float()).all()
        ):
            raise ValueError("expected finite data and positive finite scales")

    @property
    def nbytes(self) -> int:
        return self.data.nbytes + self.scale.nbytes

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Decode in FP32 before the final cast. Tail tiles keep their true shape."""
        br, bc = self.block_size
        m, n = self.data.shape
        row = torch.arange(m, device=self.data.device) // br
        col = torch.arange(n, device=self.data.device) // bc
        return _cast(self.data.float() * self.scale.float()[row[:, None], col], dtype)


def load_fp8(
    root: Path, weight: str, scale: str, *, block_size: tuple[int, int], scale_dtype: torch.dtype
) -> FP8Weight:
    """Read one named projection from a single file or indexed local checkpoint."""
    _tile(block_size)
    names = {torch.float32: "F32", torch.float8_e8m0fnu: "F8_E8M0"}
    if scale_dtype not in names:
        raise ValueError("expected FP32 or UE8M0 scales")
    data, scales = _read_pair(Path(root), weight, scale, ("F8_E4M3", names[scale_dtype]))
    return FP8Weight(data, scales, block_size)
