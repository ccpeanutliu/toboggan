"""M5-Muse-C：對照 HF 5.27.0 實際輸出的參數，另造不完整與混版的檔案。"""

import json

import pytest
import torch
from safetensors.torch import save_file

from engine.loader.muse import load_muse
from tests.support.tiny import build_tiny_muse

EMBED = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"
VISION = "model.vision_projection.weight"
INDEX = "model.safetensors.index.json"


@pytest.fixture(scope="module")
def hf():
    return build_tiny_muse()


@pytest.fixture
def state(hf, tmp_path):
    hf.config.to_json_file(tmp_path / "config.json")
    return hf.state_dict()


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_text_tensor_matches_hf(hf, tmp_path, sharded, dtype):
    hf.save_pretrained(tmp_path, max_shard_size="256KB" if sharded else "10MB")
    assert (tmp_path / INDEX).is_file() is sharded
    loaded = load_muse(tmp_path, dtype=dtype, device="cpu")
    assert loaded.cfg.layer_types == hf.config.text_config.layer_types
    assert loaded.cfg.hidden_size == hf.config.text_config.hidden_size
    expected = {**hf.model.language_model.state_dict(), HEAD: hf.lm_head.weight}
    assert loaded.state.keys() == expected.keys()
    assert loaded.ignored == len(hf.state_dict()) - len(expected) == 25
    for name, tensor in expected.items():
        torch.testing.assert_close(loaded.state[name], tensor.to(dtype), rtol=0, atol=0)


def test_bf16_text_only_checkpoint(state, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "dtype": "bfloat16"}))
    text = {k: t.bfloat16() for k, t in state.items() if not k.startswith("model.vision")}
    save_file(text, tmp_path / "model.safetensors")
    loaded = load_muse(tmp_path, dtype=torch.bfloat16)
    assert loaded.ignored == 0
    assert len(loaded.state) == len(text) == 51
    for name, tensor in text.items():
        assert torch.equal(loaded.state[name.removeprefix("model.language_model.")], tensor)


@pytest.mark.parametrize(
    "case",
    [
        "missing_head",
        "missing_embedding",
        "unknown",
        "qwen",
        "unknown_vision",
        "shape",
        "vision_shape",
        "dtype",
    ],
)
def test_rejects_invalid_tensor_even_in_skipped_branch(state, tmp_path, case):
    if case == "missing_head":
        del state[HEAD]
    elif case == "missing_embedding":
        del state[EMBED]
    elif case == "unknown":
        state["model.language_model.layers.0.unknown"] = torch.ones(1)
    elif case == "qwen":
        state["model.language_model.layers.0.linear_attn.A_log"] = torch.ones(1)
    elif case == "unknown_vision":
        state["model.vision_tower.fake.weight"] = torch.ones(1)
    elif case == "dtype":
        state[HEAD] = state[HEAD].bfloat16()
    else:
        key = VISION if case == "vision_shape" else HEAD
        state[key] = state[key].t().contiguous()
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        load_muse(tmp_path)


@pytest.mark.parametrize(
    "case", ["model_type", "text_config", "vision_config", "architectures", "pattern"]
)
def test_rejects_other_model_or_layer_pattern(state, tmp_path, case):
    path = tmp_path / "config.json"
    cfg = json.loads(path.read_text())
    if case == "architectures":
        cfg[case] = ["Qwen3_5ForConditionalGeneration"]
    elif case == "pattern":
        cfg["text_config"]["layer_types"][0] = "full_attention"
    elif case == "model_type":
        cfg[case] = "qwen3_5"
    else:
        cfg[case]["model_type"] = "qwen3_5_text"
    path.write_text(json.dumps(cfg))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        load_muse(tmp_path)


@pytest.mark.parametrize(
    "case",
    [
        "control",
        "duplicate_tensor",
        "duplicate_json_key",
        "wrong_shard",
        "unindexed",
        "missing_shard",
        "extra_file",
    ],
)
def test_index_and_disk_must_agree(state, tmp_path, case):
    left, right = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    index = {name: left if name != HEAD else right for name in state}
    second = {HEAD: state.pop(HEAD)}
    if case == "duplicate_tensor":
        state[HEAD] = second[HEAD]
    elif case == "wrong_shard":
        # 兩片都仍列在索引，所有鍵也都在磁碟上，只有單一張量的歸屬錯誤。
        index[EMBED] = right
    elif case == "unindexed":
        del index[VISION]
    elif case == "extra_file":
        save_file({"extra": torch.zeros(1)}, tmp_path / "another.safetensors")
    raw = json.dumps({"weight_map": index})
    if case == "duplicate_json_key":
        raw = raw.replace('"weight_map": {', f'"weight_map": {{"{HEAD}": "{left}", ')
    (tmp_path / INDEX).write_text(raw)
    save_file(state, tmp_path / left)
    if case != "missing_shard":
        save_file(second, tmp_path / right)
    if case == "control":
        assert torch.equal(load_muse(tmp_path).state[HEAD], second[HEAD])
        return
    with pytest.raises(ValueError):
        load_muse(tmp_path)


def test_rejects_unapproved_output_precision(state, tmp_path):
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        load_muse(tmp_path, dtype=torch.float16)


def test_truncated_safetensors_is_an_input_error(state, tmp_path):
    path = tmp_path / "model.safetensors"
    save_file(state, path)
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError):
        load_muse(tmp_path)
