"""Golden 工具的測試：用 tiny-config 模型在 CPU 上跑，並用另一條獨立的 HF 路徑核對存下來的值。"""

from __future__ import annotations

import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.conftest import THINKING, tiny_config
from tools.golden.generate import GoldenError, generate, main, saved_positions, summarize

SHORT = ["raw_short_en", "chat_hello", "chat_tool_weather"]


def _reference(model_path, input_ids: torch.Tensor, max_new_tokens: int):  # noqa: ANN201
    """不經過 golden 工具，直接用 transformers 算出同一組值。"""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.float32, local_files_only=True
    ).eval()
    with torch.inference_mode():
        out = model(input_ids=input_ids[None], output_hidden_states=True, use_cache=False)
        last_hidden = model.model(input_ids=input_ids[None], use_cache=False).last_hidden_state
        generated = model.generate(
            input_ids=input_ids[None],
            do_sample=False,
            max_new_tokens=max_new_tokens,
            attention_mask=torch.ones(1, input_ids.numel(), dtype=torch.long),
        )
    return out, last_hidden[0], generated[0, input_ids.numel() :], model


@pytest.mark.parametrize("kind", ["qwen3_8", "qwen4"])
def test_golden_matches_an_independent_forward(kind, request, tmp_path):
    model_path = request.getfixturevalue(f"tiny_{kind}")
    cfg = tiny_config(model_path, tmp_path)
    manifest = generate(cfg, "tiny", "fp32", prompt_ids=SHORT)
    assert [e["status"] for e in manifest["prompts"]] == ["ok"] * 3
    assert manifest["loading"]["unexpected_keys"] == 0
    assert manifest["final_module"] == {"qwen3_8": "norm", "qwen4": "hyper_connection_mixer"}[kind]
    assert manifest["kernels"]["gdn_impl"] == "torch"
    num_layers = manifest["num_layers"]
    assert num_layers == 8

    out_dir = tmp_path / "golden" / "tiny" / "fp32"
    for entry in manifest["prompts"]:
        tensors = load_file(out_dir / entry["file"])
        ids = tensors["input_ids"]
        assert ids.numel() == entry["n_tokens"]
        out, last_hidden, greedy, reference_model = _reference(model_path, ids, 16)
        hidden = out.hidden_states

        # Qwen4 的 hidden_states[0] 是 embedding 複製成 hc_count 條 residual stream 之後的值
        streams = 4 if kind == "qwen4" else 1
        assert torch.equal(tensors["embed"].repeat(1, streams), hidden[0][0])
        # transformers 的 hidden_states[i + 1] 是第 i 層的輸出；最後一個被換成 lm_head 的輸入，所以只比到倒數第二層
        for i in range(num_layers - 1):
            assert torch.allclose(tensors[f"layer.{i:03d}"], hidden[i + 1][0], atol=1e-6), i
        # 最後一層的原始輸出是改用 hook 的理由：output_hidden_states 拿不到它。
        # 驗證方式：把它過一次 final 模組，要得到 lm_head 的輸入。
        last_layer = tensors[f"layer.{num_layers - 1:03d}"]
        assert last_layer.shape[-1] == hidden[num_layers - 1].shape[-1]
        final_module = getattr(reference_model.model, manifest["final_module"])
        with torch.inference_mode():
            assert torch.allclose(final_module(last_layer[None])[0], tensors["final"], atol=1e-6)
        assert torch.allclose(tensors["final"], last_hidden, atol=1e-6)
        assert torch.allclose(tensors["logits_last"], out.logits[0, -1], atol=1e-5)
        assert torch.equal(tensors["topk_indices"][:, 0].long(), out.logits[0].argmax(-1))
        assert torch.allclose(tensors["topk_values"][:, 0], out.logits[0].max(-1).values, atol=1e-5)
        assert torch.equal(tensors["greedy_ids"], greedy)
        assert entry["greedy_ids"] == greedy.tolist()
        assert entry["teacher_forced"]["mismatches"] == 0
        assert entry["modules_captured"] is (entry["n_tokens"] <= 64)
        if kind == "qwen4":
            # 每層輸出是 hc_count(4) 條 residual stream 接在一起
            assert tensors["layer.000"].shape[-1] == 4 * tensors["final"].shape[-1]


@pytest.mark.parametrize("kind", ["qwen3_8", "qwen4"])
def test_causal_lm_gives_the_same_logits_as_the_full_vlm_class(kind, request):
    """真實 checkpoint 的 architectures 是 *ForConditionalGeneration；golden 用 AutoModelForCausalLM 載入。"""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    model_path = request.getfixturevalue(f"tiny_{kind}")
    ids = torch.randint(0, 400, (1, 50), generator=torch.Generator().manual_seed(1))
    text_only = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.float32).eval()
    full = AutoModelForImageTextToText.from_pretrained(str(model_path), dtype=torch.float32).eval()
    assert "ForConditionalGeneration" in type(full).__name__
    with torch.inference_mode():
        assert torch.equal(text_only(input_ids=ids).logits, full(input_ids=ids).logits)


def test_long_prompts_keep_head_and_tail_positions(tiny_qwen3_8, tmp_path):
    assert saved_positions(10, 64).tolist() == list(range(10))
    assert saved_positions(100, 6).tolist() == [0, 1, 2, 97, 98, 99]
    cfg = tiny_config(tiny_qwen3_8, tmp_path, max_saved_positions=64)
    entry = generate(cfg, "tiny", "fp32", prompt_ids=["raw_repeat"])["prompts"][0]
    assert (
        entry["n_tokens"] > 64 and entry["saved_positions"] == 64 and not entry["modules_captured"]
    )
    tensors = load_file(tmp_path / "golden" / "tiny" / "fp32" / entry["file"])
    n = entry["n_tokens"]
    assert tensors["positions"].tolist() == [*range(32), *range(n - 32, n)]
    assert tensors["layer.003"].shape[0] == 64 and tensors["topk_indices"].shape[0] == n
    assert not any(k.startswith("module.") for k in tensors)


def test_bf16_run_stores_bf16_tensors(tiny_qwen3_8, tmp_path):
    entry = generate(
        tiny_config(tiny_qwen3_8, tmp_path), "tiny", "bf16", prompt_ids=["raw_short_en"]
    )["prompts"][0]
    assert entry["status"] == "ok" and entry["tensors"]["layer.000"]["dtype"] == "bfloat16"
    assert entry["tensors"]["logits_last"]["dtype"] == "float32"


def test_resume_skips_finished_prompts(tiny_qwen3_8, tmp_path):
    cfg = tiny_config(tiny_qwen3_8, tmp_path)
    first = generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en"])
    path = tmp_path / "golden" / "tiny" / "fp32" / "raw_short_en.safetensors"
    mtime = path.stat().st_mtime_ns
    second = generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en", "raw_one_word"])
    assert second["prompts"][0]["resumed"] is True and second["prompts"][1]["resumed"] is False
    assert path.stat().st_mtime_ns == mtime
    assert second["prompts"][0]["file_sha256"] == first["prompts"][0]["file_sha256"]
    third = generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en"], resume=False)
    assert third["prompts"][0]["resumed"] is False


def test_incomplete_checkpoint_is_rejected(tiny_qwen3_8, tmp_path):
    """少一個 tensor 的 checkpoint 會被隨機初始化補上，跑得動但數值是錯的；必須直接中止。"""
    broken = tmp_path / "broken"
    shutil.copytree(tiny_qwen3_8, broken)
    weights = load_file(broken / "model.safetensors")
    victim = next(k for k in weights if "layers.2" in k and "mlp" in k)
    del weights[victim]
    save_file(weights, broken / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(GoldenError, match="權重沒有完整載入"):
        generate(
            tiny_config(broken, tmp_path / "work"), "tiny", "fp32", prompt_ids=["raw_short_en"]
        )


def test_one_bad_prompt_does_not_stop_the_rest(tiny_qwen3_8, tmp_path):
    cfg = tiny_config(
        tiny_qwen3_8, tmp_path, thinking={k: v for k, v in THINKING.items() if k != "low"}
    )
    manifest = generate(cfg, "tiny", "fp32", prompt_ids=["chat_math_low", "chat_hello"])
    bad, good = manifest["prompts"]
    assert bad["status"] == "error" and "low" in bad["error"]
    assert good["status"] == "ok"
    summary = summarize(manifest)
    assert summary["prompts"][0]["status"] == "error"
    assert not any(k.startswith("module.") for k in summary["prompts"][1]["tensors"])
    assert summary["prompts"][1]["nonfinite"] == 0


def test_cli(tiny_qwen3_8, tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = {json.dumps(str(tmp_path / "w"))}\n'
        f'[models.tiny]\npath = {json.dumps(str(tiny_qwen3_8))}\nserved_name = "x"\n'
        '[models.tiny.golden]\ndevice_map = "cpu"\nmax_new_tokens = 4\n'
        "[models.tiny.golden.thinking]\ndefault = {}\noff = { enable_thinking = false }\n"
        'low = { reasoning_effort = "low" }\n'
    )
    assert (
        main(
            [
                "--config",
                str(config),
                "--model",
                "tiny",
                "--dtype",
                "fp32",
                "--prompts",
                "raw_one_word",
            ]
        )
        == 0
    )
    manifest = json.loads(
        (tmp_path / "w" / "golden" / "tiny" / "fp32" / "manifest.json").read_text()
    )
    assert len(manifest["prompts"][0]["greedy_ids"]) == 4
    assert main(["--config", str(config), "--model", "nope", "--dtype", "fp32"]) == 2


def test_submodule_outputs_are_the_real_intermediate_values(tiny_qwen3_8, tmp_path):
    """子模組的輸出要是真的中間值：用它們重組出每一層的輸出。"""
    from transformers import AutoModelForCausalLM

    manifest = generate(
        tiny_config(tiny_qwen3_8, tmp_path), "tiny", "fp32", prompt_ids=["raw_short_en"]
    )
    tensors = load_file(tmp_path / "golden" / "tiny" / "fp32" / "raw_short_en.safetensors")
    model = AutoModelForCausalLM.from_pretrained(str(tiny_qwen3_8), dtype=torch.float32).eval()
    layers = model.model.layers
    previous = tensors["embed"]
    for i in range(manifest["num_layers"]):
        prefix = f"module.model.layers.{i}"
        mixer = "self_attn" if hasattr(layers[i], "self_attn") else "linear_attn"
        expected_keys = {
            f"{prefix}.{name}"
            for name in ("input_layernorm", mixer, "post_attention_layernorm", "mlp")
        }
        assert expected_keys <= tensors.keys()
        with torch.inference_mode():
            # input_layernorm 的輸出 = 對上一層輸出做 norm
            assert torch.allclose(
                layers[i].input_layernorm(previous), tensors[f"{prefix}.input_layernorm"], atol=1e-6
            )
            # 這一層的輸出 = 輸入 + token mixer 的輸出 + mlp 的輸出（reference 的 residual 結構）
            after_mixer = previous + tensors[f"{prefix}.{mixer}"]
            assert torch.allclose(
                layers[i].post_attention_layernorm(after_mixer),
                tensors[f"{prefix}.post_attention_layernorm"],
                atol=1e-5,
            )
            rebuilt = after_mixer + tensors[f"{prefix}.mlp"]
        assert torch.allclose(rebuilt, tensors[f"layer.{i:03d}"], atol=1e-5), i
        previous = tensors[f"layer.{i:03d}"]


def test_tuple_outputs_are_all_saved(tiny_qwen4, tmp_path):
    """Qwen4 的 hyper-connection 回傳 (mixed_input, hyper_input, injection_weights)，三個都要存。"""
    generate(tiny_config(tiny_qwen4, tmp_path), "tiny", "fp32", prompt_ids=["raw_short_en"])
    tensors = load_file(tmp_path / "golden" / "tiny" / "fp32" / "raw_short_en.safetensors")
    base = "module.model.layers.0.attn_hyper_connection"
    n = tensors["input_ids"].numel()
    assert tensors[base].shape == (n, 64)  # mixed_input：hidden_size
    assert tensors[f"{base}#1"].shape == (n, 256)  # hyper_input：hc_count × hidden_size
    assert tensors[f"{base}#2"].shape == (n, 4)  # injection_weights：hc_count
    assert (
        "module.model.layers.1.ple" in tensors
    )  # n-gram embedding 在第 2 層（ple_layer_ids = [2]）


def test_stale_results_are_not_reused(tiny_qwen3_8, tmp_path):
    """沿用舊結果的條件：指紋相同，而且資料檔沒有被動過。"""
    cfg = tiny_config(tiny_qwen3_8, tmp_path)
    out = tmp_path / "golden" / "tiny" / "fp32"
    first = generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en"])["prompts"][0]
    assert (
        generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en"])["prompts"][0]["resumed"] is True
    )

    # 設定改了（多生成幾個 token）：指紋不同，要重算
    changed = tiny_config(tiny_qwen3_8, tmp_path, max_new_tokens=5)
    entry = generate(changed, "tiny", "fp32", prompt_ids=["raw_short_en"])["prompts"][0]
    assert entry["resumed"] is False and entry["fingerprint"] != first["fingerprint"]
    assert len(entry["greedy_ids"]) <= 5

    # 資料檔被截斷（例如寫到一半被終止）：雜湊對不上，要重算
    data = out / "raw_short_en.safetensors"
    data.write_bytes(data.read_bytes()[:-100])
    again = generate(changed, "tiny", "fp32", prompt_ids=["raw_short_en"])["prompts"][0]
    assert again["resumed"] is False and again["file_sha256"] == entry["file_sha256"]
    assert not list(out.glob("*.tmp"))


def test_kernels_are_disabled_for_the_reference_path(tiny_qwen3_8, tmp_path, monkeypatch):
    """transformers 預設會在 CUDA 上改用 Hub 的 kernel；golden 必須明確關掉。"""
    import os

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    manifest = generate(
        tiny_config(tiny_qwen3_8, tmp_path), "tiny", "fp32", prompt_ids=["raw_one_word"]
    )
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    assert (
        manifest["kernels"]["USE_HUB_KERNELS"] == "NO"
        and manifest["loading"]["use_kernels"] is False
    )
    assert manifest["generation_defaults"]["top_k"] == 20  # 模型自己的預設值有被記下來
    with pytest.raises(Exception, match="gdn_impl"):
        generate(tiny_config(tiny_qwen3_8, tmp_path, gdn_impl="fast"), "tiny", "fp32")


def test_resume_binds_to_weight_contents(tiny_qwen3_8, tmp_path):
    """同名、同大小的另一版權重不能沿用舊 golden。"""
    from tests.support.tiny import save_tiny
    from tools.common.version import sha256_file

    work = tmp_path / "work"
    a = tiny_qwen3_8
    b = save_tiny("qwen3_8", tmp_path / "other", seed=42)
    shard = "model.safetensors"
    assert (a / shard).stat().st_size == (b / shard).stat().st_size
    assert sha256_file(a / shard) != sha256_file(b / shard)
    assert sha256_file(a / "config.json") == sha256_file(b / "config.json")

    def run(path, *, resume=True):
        return generate(
            tiny_config(path, work, max_new_tokens=4),
            "tiny",
            "fp32",
            prompt_ids=["raw_short_en"],
            resume=resume,
        )["prompts"][0]

    first, changed = run(a), run(b)
    assert changed["resumed"] is False
    assert changed["fingerprint"] != first["fingerprint"]
    assert run(b)["resumed"] is True
    assert changed["file_sha256"] == run(b, resume=False)["file_sha256"]


def test_resume_is_bound_to_device_settings(tiny_qwen3_8, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cfg = tiny_config(tiny_qwen3_8, tmp_path, max_new_tokens=1)

    def run():
        return generate(cfg, "tiny", "fp32", prompt_ids=["raw_short_en"])["prompts"][0]["resumed"]

    assert not run()
    assert run()
    cfg["models"]["tiny"]["golden"]["max_memory"] = {"cpu": "2GiB"}
    assert not run()
    cfg["models"]["tiny"]["golden"]["cuda_visible_devices"] = "0"
    assert not run()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert not run()
