"""tools/layerdiff 的判定：通過、第一個超標的位置、golden 不完整、結構對不上。"""

from __future__ import annotations

import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.conftest import THINKING, tiny_config
from tools.golden.generate import generate
from tools.layerdiff.__main__ import main

PROMPTS = ["raw_short_en", "chat_tool_weather", "raw_long"]


@pytest.fixture(scope="module")
def golden_fp32(tiny_qwen3_8, tmp_path_factory):
    work = tmp_path_factory.mktemp("layerdiff-golden")
    generate(tiny_config(tiny_qwen3_8, work), "tiny", "fp32", prompt_ids=PROMPTS)
    return work / "golden" / "tiny" / "fp32"


@pytest.fixture
def setup(tiny_qwen3_8, golden_fp32, tmp_path):
    """複製一份 golden 讓測試可以改，回傳 (config 路徑, golden 目錄)。"""
    gdir = tmp_path / "golden" / "tiny" / "fp32"
    shutil.copytree(golden_fp32, gdir)
    config = tmp_path / "cfg.toml"
    thinking = "\n".join(
        f"{k} = {{{', '.join(f'{kk} = {json.dumps(v)}' for kk, v in kv.items())}}}"
        for k, kv in THINKING.items()
    )
    config.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = "{tmp_path}"\n\n'
        f'[models.tiny]\npath = "{tiny_qwen3_8}"\nserved_name = "fake"\n\n'
        f"[models.tiny.golden.thinking]\n{thinking}\n"
    )
    return config, gdir


def run(config, tmp_path, *extra) -> tuple[int, dict]:
    out = tmp_path / "report.json"
    args = ["--config", str(config), "--model", "tiny", "--dtype", "fp32", "--out", str(out)]
    rc = main(args + list(extra))
    return rc, json.loads(out.read_text()) if out.exists() else {}


def corrupt(gdir, prompt, key, fn):
    meta = json.loads((gdir / f"{prompt}.json").read_text())
    tensors = load_file(gdir / meta["file"])
    tensors[key] = fn(tensors[key])
    save_file(tensors, gdir / meta["file"])


def test_passes_and_checks_everything(setup, tmp_path):
    config, _ = setup
    rc, report = run(config, tmp_path, "--prompts", ",".join(PROMPTS))
    assert rc == 0, report.get("failed")
    assert report["passed"] == 3 and report["missing"] == {}
    by_id = {r["prompt"]: r for r in report["results"]}
    assert any(x["key"].startswith("module.") for x in by_id["raw_short_en"]["layers"])
    assert all(r["greedy"]["status"] == "match" for r in report["results"])
    assert all(r["frontend"]["match"] for r in report["results"])
    # 超過 max_saved_positions（tiny 設定是 512）的 prompt 只存了頭尾位置，比對的是那些位置
    assert by_id["raw_long"]["n_tokens"] > 512 and by_id["raw_long"]["saved_positions"] == 512


def test_incomplete_golden_is_not_a_pass(setup, tmp_path):
    config, _ = setup
    rc, report = run(config, tmp_path)  # 沒指定 --prompts：要全部 20 個
    assert rc == 1
    assert report["passed"] == 3 and len(report["missing"]) == 17
    rc, report = run(config, tmp_path, "--allow-partial")
    assert rc == 0 and len(report["missing"]) == 17


def test_errored_golden_entry_is_reported(setup, tmp_path):
    config, gdir = setup
    meta = json.loads((gdir / "raw_short_en.json").read_text())
    meta["status"] = "error"
    (gdir / "raw_short_en.json").write_text(json.dumps(meta))
    rc, _ = run(config, tmp_path, "--prompts", "raw_short_en")
    assert rc == 2  # 指定的 prompt 不能用


@pytest.mark.parametrize(
    "keys, expected",
    [
        (["layer.005", "layer.006", "layer.007", "final"], "layer.005"),
        # 同一層裡 self_attn 先於 post_attention_layernorm 與 mlp 執行；下游也超標時要回報 self_attn
        (
            [
                "module.model.layers.3.mlp",
                "module.model.layers.3.post_attention_layernorm",
                "module.model.layers.3.self_attn",
                "layer.003",
            ],
            "module.model.layers.3.self_attn",
        ),
        (
            ["module.model.layers.1.mlp", "module.model.layers.1.linear_attn", "layer.001"],
            "module.model.layers.1.linear_attn",
        ),
    ],
)
def test_reports_the_first_bad_place_in_execution_order(setup, tmp_path, keys, expected):
    config, gdir = setup
    for key in keys:  # 模擬一個 bug 往下游傳：從它開始之後的值都不對
        corrupt(gdir, "raw_short_en", key, lambda t: t * 1.01)
    rc, report = run(config, tmp_path, "--prompts", "raw_short_en", "--no-greedy")
    assert rc == 1
    assert report["results"][0]["first_layer_over_tol"] == expected


def test_one_bad_position_is_not_diluted(setup, tmp_path):
    config, gdir = setup

    def one_position(t):
        t = t.clone()
        t[-1] += t[-1].abs().mean() * 2.5e-4  # 只改最後一個位置
        return t

    corrupt(gdir, "raw_long", "layer.002", one_position)
    rc, report = run(config, tmp_path, "--prompts", "raw_long", "--no-greedy")
    item = next(x for x in report["results"][0]["layers"] if x["key"] == "layer.002")
    assert item["rel_err"] < 1e-5  # 整體平均看不出來
    assert item["max_position_rel_err"] > 1e-4 and not item["ok"]
    assert rc == 1


def test_golden_of_another_dtype_is_a_structural_error(setup, tmp_path):
    config, gdir = setup
    for f in gdir.glob("*.safetensors"):
        t = load_file(f)
        save_file({k: v.bfloat16() if v.is_floating_point() else v for k, v in t.items()}, f)
    rc, report = run(config, tmp_path, "--prompts", "raw_short_en", "--no-greedy")
    assert rc == 2
    assert "bfloat16" in report["results"][0]["error"]


def test_frontend_mismatch_fails(setup, tmp_path):
    config, gdir = setup
    corrupt(gdir, "raw_short_en", "input_ids", lambda t: torch.cat([t, t[-1:]]))
    # input_ids 變長了，engine 的整段 forward 和 golden 的位置對不上之前，frontend 就先不一致
    rc, report = run(config, tmp_path, "--prompts", "raw_short_en", "--no-greedy")
    assert rc in (1, 2)
    r = report["results"][0]
    assert r.get("frontend", {}).get("match") is False or "error" in r
