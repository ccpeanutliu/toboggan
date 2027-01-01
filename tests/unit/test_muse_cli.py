"""Exercise startup policy without loading real weights or touching a GPU."""

import json

import pytest
import torch

from engine.server.__main__ import configure_muse, parse_args


def configure(path, *flags, kind="muse_glimmer", device="cuda", profile="default"):
    (path / "config.json").write_text(json.dumps({"model_type": kind}))
    args = parse_args(["--model", str(path), *flags])
    return configure_muse(args, path, device, torch.bfloat16, profile), args


def test_muse_defaults_and_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation: not including_emulation
    )
    muse, args = configure(tmp_path, "--enable-auto-tool-choice", "--tool-call-parser", "muse")
    assert muse and args.max_model_len == 8192 and args.max_num_seqs == 1
    assert args.tool_call_parser == "muse"
    muse, args = configure(tmp_path, kind="qwen3_5", device="cpu")
    assert not muse and args.max_model_len is None and args.max_num_seqs == 32
    with pytest.raises(SystemExit):
        configure(tmp_path, "--tool-call-parser", "muse", kind="qwen3_5")


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-num-seqs", "9"],
        ["--max-model-len", "8193"],
        ["--max-model-len", "auto"],
        ["--reasoning-parser", "qwen3"],
        ["--tool-call-parser", "qwen3_coder"],
        ["--gpu-memory-utilization", "1.1"],
        ["--num-gpu-blocks-override", "100"],
    ],
)
def test_reject_unsupported_muse_options(flags, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    with pytest.raises(SystemExit):
        configure(tmp_path, *flags)


def test_no_silent_fallback(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        configure(tmp_path, device="cpu")
    with pytest.raises(SystemExit):
        configure(tmp_path, profile="accelerated")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: False)
    with pytest.raises(SystemExit):
        configure(tmp_path)
