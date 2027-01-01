"""CLI：vLLM 同名 flag 的子集；不支援的在啟動時報錯並列出（計畫第 9 節）。"""

from __future__ import annotations

import argparse

import pytest

from engine.server.__main__ import _parse_len, parse_args


def test_vllm_style_flags_parse():
    a = parse_args(
        ["--model", "/m", "--served-model-name", "a", "b", "--max-model-len", "32k", "-tp", "1",
         "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
         "--gpu-memory-utilization", "0.85", "--no-enable-prefix-caching", "--port", "9000"]
    )  # fmt: skip
    assert a.served_model_name == ["a", "b"] and a.max_model_len == 32000 and a.port == 9000


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("4096", 4096),
        ("32k", 32000),
        ("32K", 32768),
        ("25.6k", 25600),
        ("1M", 2**20),
        ("-1", -1),
        ("auto", -1),
    ],
)
def test_max_model_len_matches_vllm_human_readable_int(text, value):
    # vllm/utils/argparse_utils.py：小寫 10 進位、大寫 2 進位
    assert _parse_len(text) == value


def test_binary_suffix_rejects_decimals():
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_len("1.5K")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--model", "/m", "--enable-lora", "--max-loras=2"], "--enable-lora, --max-loras"),
        (["--model", "/m", "-tp", "2"], "--tensor-parallel-size"),
        (["--model", "/m", "--speculative-config", "{}"], "--speculative-config"),
        (["--model", "/m", "--tool-call-parser", "hermes"], "--tool-call-parser"),
        (["--model", "/m", "--enable-auto-tool-choice"], "--enable-auto-tool-choice"),
        (["--model", "/m", "--reasoning-parser", "deepseek_r1"], "--reasoning-parser"),
    ],
)
def test_unsupported_flags_fail_at_startup(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_local_only_by_default():
    assert parse_args(["--model", "/m"]).host == "127.0.0.1"


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.1", "example.test", ""])
def test_external_bind_requires_key_before_loading_weights(host, monkeypatch):
    from engine.server.__main__ import main

    monkeypatch.delenv("TOBOGGAN_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="TOBOGGAN_API_KEY"):
        main(["--model", "/nonexistent", "--host", host])


@pytest.mark.parametrize("value", ["", " ", "bad key", "bad\nkey", "無效", "bad,key", "=bad"])
def test_invalid_key_fails_closed_even_locally(value, monkeypatch):
    from engine.server.__main__ import main

    monkeypatch.setenv("TOBOGGAN_API_KEY", value)
    with pytest.raises(SystemExit, match="TOBOGGAN_API_KEY") as exc:
        main(["--model", "/nonexistent"])
    if value.strip():
        assert value not in str(exc.value)


def test_prefix_is_opt_in_and_uses_chunked_prefill():
    base = ["--model", "/m"]
    args = parse_args(base)
    assert not args.enable_prefix_caching and not args.enable_chunked_prefill
    assert (args.prefix_entries, args.prefix_interval) == (4, 256)
    enabled = parse_args(base + ["--enable-prefix-caching"])
    assert enabled.enable_prefix_caching and enabled.enable_chunked_prefill is None
    disabled = parse_args(base + ["--no-enable-prefix-caching", "--enable-chunked-prefill"])
    assert not disabled.enable_prefix_caching and disabled.enable_chunked_prefill


@pytest.mark.parametrize(
    "flags,expected",
    [
        (["--prefix-entries", "0"], "--prefix-entries"),
        (["--prefix-interval", "-1"], "--prefix-interval"),
        (["--block-size", "0"], "--block-size"),
        (["--block-size", "3"], "--block-size"),
        (["--max-num-batched-tokens", "128"], "--max-num-batched-tokens"),
    ],
)
def test_invalid_prefix_config(flags, expected, capsys):
    with pytest.raises(SystemExit):
        parse_args(["--model", "/m", "--enable-prefix-caching", *flags])
    assert expected in capsys.readouterr().err


def test_prefix_rejects_non_default_profile(monkeypatch):
    from engine.server.__main__ import main

    monkeypatch.delenv("TOBOGGAN_API_KEY", raising=False)
    monkeypatch.setenv("TOBOGGAN_PROFILE", "graphs")
    with pytest.raises(SystemExit, match="TOBOGGAN_PROFILE=default"):
        main(["--model", "/nonexistent", "--enable-prefix-caching"])


def test_prefix_reserves_budget_before_override_and_checks_alignment(
    monkeypatch, tiny_qwen3_8, tiny_model
):
    import torch
    import uvicorn

    from engine.server import __main__ as cli

    monkeypatch.delenv("TOBOGGAN_API_KEY", raising=False)
    monkeypatch.delenv("TOBOGGAN_PROFILE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spec = tiny_model.cache_spec
    # Exactly 8 blocks after reserving the maximum of two state checkpoints.
    budget = 2 * spec.state_bytes_per_seq + 8 * 16 * spec.kv_bytes_per_token
    monkeypatch.setattr(cli, "CPU_KV_BYTES", budget)
    monkeypatch.setattr(cli, "load_serving_model", lambda *args: (tiny_model, None))
    monkeypatch.setattr(
        uvicorn, "run", lambda *args, **kwargs: pytest.fail("must not start serving")
    )
    base = [
        "--model",
        str(tiny_qwen3_8),
        "--enable-prefix-caching",
        "--prefix-entries",
        "2",
        "--prefix-interval",
        "16",
        "--max-model-len",
        "64",
    ]
    with pytest.raises(SystemExit, match="--num-gpu-blocks-override"):
        cli.main([*base, "--num-gpu-blocks-override", "9"])
    monkeypatch.setattr(type(tiny_model), "prefill_alignment", property(lambda self: 32))
    with pytest.raises(SystemExit, match="prefill_alignment"):
        cli.main(base)


@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize("requested", [True, False, None])
def test_resolve_prefix_after_dtype(fp32, requested):
    import torch

    from engine.server.__main__ import resolve_chunked_prefill

    flags = ["--model", "/m", "--enable-prefix-caching"]
    if requested is not None:
        flags.append("--enable-chunked-prefill" if requested else "--no-enable-chunked-prefill")
    args = parse_args(flags)
    dtype = torch.float32 if fp32 else torch.bfloat16
    if requested is not None and requested != fp32:
        with pytest.raises(SystemExit, match="chunked-prefill"):
            resolve_chunked_prefill(args, dtype)
    else:
        assert resolve_chunked_prefill(args, dtype) is fp32
