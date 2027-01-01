"""Exercise both release gates without requiring the full snapshot."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools import muse_preflight as check
from tools.common.version import build_manifest, sha256_file

INDEX = "model.safetensors.index.json"
SHARD = "model-00001-of-00001.safetensors"
KEY = "lm_head.weight"


def test_pinned_manifest():
    assert sha256_file(check.MANIFEST) == check.MANIFEST_SHA256
    names = {line.split("  ")[1] for line in check.MANIFEST.read_text().splitlines()}
    assert names == {
        INDEX,
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        *(f"model-{i:05}-of-00012.safetensors" for i in range(1, 13)),
    }


def _pin(root: Path, monkeypatch):
    manifest = root / "manifest"
    manifest.write_text(build_manifest(root, [INDEX, SHARD, "config.json"]))
    monkeypatch.setattr(check, "MANIFEST", manifest)
    monkeypatch.setattr(check, "MANIFEST_SHA256", sha256_file(manifest))


@pytest.fixture()
def release(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text("{}")
    index = {"metadata": {"total_size": 12}, "weight_map": {KEY: SHARD}}
    (root / INDEX).write_text(json.dumps(index))
    save_file({KEY: torch.zeros((2, 3), dtype=torch.bfloat16)}, root / SHARD)
    _pin(root, monkeypatch)
    monkeypatch.setattr(check, "_reference_shapes", lambda _: {KEY: (2, 3)})
    monkeypatch.setattr(check, "probe_inputs", lambda _: {"probe": "ok"})
    return root


def test_verified_only_after_physical_check(release):
    report = check.inspect_release(release)
    assert report["weights_verified"] and not report["inference_verified"]
    assert report["text_tensors"] == report["tensors"] == report["shards"] == 1
    assert report["text_bf16_bytes"] == report["bf16_bytes"] == 12
    assert report["inputs"] == {"probe": "ok"}
    assert not check.inspect_release(release, metadata_only=True)["weights_verified"]


@pytest.mark.parametrize("name", ["config.json", INDEX, SHARD, "manifest"])
def test_reject_mixed_or_damaged_snapshot(release, name):
    (release / name).write_text("damaged")
    with pytest.raises(ValueError, match="revision mismatch|unexpected Muse manifest"):
        check.inspect_release(release)


def test_reject_extra_tokenizer_file(release):
    (release / "added_tokens.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected tokenizer input"):
        check.inspect_release(release, metadata_only=True)


def test_missing_metadata_stops_before_probe(release):
    (release / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        check.inspect_release(release, metadata_only=True)


def test_report_partial_installation_and_fail_closed(release):
    (release / SHARD).rename(release / "wrong.safetensors")
    report = check.inspect_release(release, metadata_only=True)
    assert report["missing"] == [SHARD] and report["extra"] == ["wrong.safetensors"]
    assert not report["weights_verified"]
    with pytest.raises(ValueError, match="1 missing, 1 extra"):
        check.inspect_release(release)


@pytest.mark.parametrize(
    "key, shard, size, error",
    [
        ("wrong", SHARD, 12, "index tensors"),
        (KEY, "../other.safetensors", 12, "index shards"),
        (KEY, SHARD, 16, "reference size"),
    ],
)
def test_index_against_reference_and_manifest(release, monkeypatch, key, shard, size, error):
    index = {"metadata": {"total_size": size}, "weight_map": {key: shard}}
    (release / INDEX).write_text(json.dumps(index))
    _pin(release, monkeypatch)
    with pytest.raises(ValueError, match=error):
        check.inspect_release(release, metadata_only=True)


@pytest.mark.parametrize(
    "key, shape, dtype, error",
    [
        ("wrong", (2, 3), torch.bfloat16, "tensor names"),
        (KEY, (3, 2), torch.bfloat16, "expected BF16"),
        (KEY, (2, 3), torch.float16, "expected BF16"),
    ],
)
def test_header_against_index_and_reference(release, monkeypatch, key, shape, dtype, error):
    save_file({key: torch.zeros(shape, dtype=dtype)}, release / SHARD)
    _pin(release, monkeypatch)
    with pytest.raises(ValueError, match=error):
        check.inspect_release(release)


def test_explicit_metadata_only_cli(release, monkeypatch, capsys):
    (release / SHARD).unlink()
    output = release.parent / "report.json"
    args = ["probe", "--model-dir", str(release), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2 and not output.exists()
    monkeypatch.setattr(sys, "argv", [*args, "--metadata-only"])
    check.main()
    report = json.loads(output.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert not report["weights_verified"] and report["missing"] == [SHARD]
