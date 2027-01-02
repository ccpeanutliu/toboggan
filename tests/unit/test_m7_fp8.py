import json

import pytest
import torch
from safetensors.torch import save_file
from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

from engine.loader.fp8 import FP8Weight, load_fp8

W, S = "layer.weight", "layer.scale"
F8 = torch.float8_e4m3fn
E8 = torch.float8_e8m0fnu


def read(root, dtype=torch.float32):
    return load_fp8(root, W, S, block_size=(2, 3), scale_dtype=dtype)


def fixture(dtype=torch.float32):
    return {
        W: torch.arange(-7, 8).reshape(3, 5).to(F8),
        S: torch.tensor([[1, 0.5], [2, 4]], dtype=dtype),
    }


@pytest.mark.parametrize("dtype", [torch.float32, E8])
@pytest.mark.parametrize("sharded", [False, True])
def test_check_headers_and_read_mixed_tail_tiles(tmp_path, dtype, sharded):
    state = fixture(dtype)
    if sharded:
        mapping = {W: "1.safetensors", S: "2.safetensors"}
        for name, path in mapping.items():
            save_file({name: state[name]}, tmp_path / path)
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    else:
        save_file(state, tmp_path / "model.safetensors")
    q = read(tmp_path, dtype)
    assert q.nbytes == 15 + state[S].nbytes
    hf = _dequantize_fp8_weight(state[W], state[S], [2, 3], torch.float32)
    assert torch.equal(q.dequantize(), hf)
    assert q.dequantize(torch.bfloat16)[-1, -1] == 28


@pytest.mark.parametrize(
    "data", [torch.ones(3, 5), torch.ones(3, 5, dtype=torch.float8_e5m2), torch.zeros(3, dtype=F8)]
)
def test_wrong_weight_header(tmp_path, data):
    save_file(fixture() | {W: data}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="header"):
        read(tmp_path)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_reject_bad_multiplier(tmp_path, bad):
    state = fixture()
    state[S][1, 1] = bad
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="positive"):
        read(tmp_path)


def test_requires_exact_grid_encoding_and_keys(tmp_path):
    state = fixture()
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="header"):
        read(tmp_path, E8)
    with pytest.raises(ValueError, match="grid"):
        FP8Weight(state[W], state[S][:1], (2, 3))
    save_file({W: state[W]}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing"):
        read(tmp_path)


def test_invalid_index_rejected(tmp_path):
    save_file(fixture(), tmp_path / "model.safetensors")
    index = tmp_path / "model.safetensors.index.json"
    for content in (
        '{"weight_map":{},"weight_map":{}}',
        '{"weight_map":{"layer.weight":"../other.safetensors"}}',
        '{"weight_map":{"layer.weight":"model.safetensors"}}',
    ):
        index.write_text(content)
        with pytest.raises(ValueError, match="index"):
            read(tmp_path)


def test_nonfinite_and_narrow_output():
    state = fixture()
    with pytest.raises(ValueError, match="finite"):
        FP8Weight(torch.tensor([[float("nan")]], dtype=F8), torch.ones(1, 1), (1, 1))
    q = FP8Weight(state[W], state[S] * 65536, (2, 3))
    with pytest.raises(ValueError, match="nonfinite"):
        q.dequantize(torch.float16)
    with pytest.raises(ValueError, match="dtype"):
        q.dequantize(torch.int8)


@pytest.mark.parametrize("size", [(0, 2), (-1, 3), (True, 2), (2, 2.5), (3,), None])
def test_bad_block(size):
    state = fixture()
    with pytest.raises(ValueError, match="block"):
        FP8Weight(state[W], state[S], size)
