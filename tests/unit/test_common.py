from __future__ import annotations

import json
import subprocess
import tarfile

import pytest
import torch

from tools.bundle import bundle
from tools.common.config import ConfigError, load_config
from tools.common.stats import tensor_stats
from tools.common.version import (
    MANIFEST_FILE,
    VERSION_FILE,
    build_manifest,
    sha256_text,
    verify_manifest,
)
from tools.golden.prompts import LONG_PROMPT_IDS, PROMPTS


def test_tensor_stats_counts_nonfinite_separately():
    stats = tensor_stats(torch.tensor([1.0, -3.0, float("nan"), float("inf")]))
    assert (stats["nan"], stats["inf"]) == (1, 1)
    assert stats["max_abs"] == 3.0
    assert stats["mean"] == -1.0


def test_tensor_stats_all_nonfinite():
    stats = tensor_stats(torch.tensor([float("nan")], dtype=torch.bfloat16))
    assert stats["nan"] == 1 and stats["mean"] is None and stats["dtype"] == "bfloat16"


def test_manifest_detects_tampering(tmp_path):
    (tmp_path / "a.py").write_text("print(1)\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("hello\n")
    manifest = build_manifest(tmp_path, ["sub/b.txt", "a.py"])
    (tmp_path / MANIFEST_FILE).write_text(manifest)
    (tmp_path / VERSION_FILE).write_text(
        json.dumps({"commit": "c" * 40, "dirty": False, "tree_sha256": sha256_text(manifest)})
    )
    assert verify_manifest(tmp_path)["problems"] == []

    (tmp_path / "a.py").write_text("print(2)\n")
    assert verify_manifest(tmp_path)["problems"] == ["內容被改過：a.py"]
    (tmp_path / "sub" / "b.txt").unlink()
    assert "缺少檔案：sub/b.txt" in verify_manifest(tmp_path)["problems"]


def _git(root, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_bundle_roundtrip(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "accept.sh").write_text("#!/bin/sh\n")
    (repo / "tools").mkdir()
    (repo / "tools" / "x.py").write_text("X = 1\n")
    (repo / ".gitignore").write_text("dist/\nignored.txt\n")
    (repo / "ignored.txt").write_text("不該進包\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")

    archive = bundle(repo / "dist", "gz", allow_dirty=False, root=repo)
    assert archive.name.startswith("engine-") and not archive.name.endswith("-dirty.tar.gz")
    out = tmp_path / "unpacked"
    with tarfile.open(archive) as tar:
        tar.extractall(out, filter="data")
    root = next(out.iterdir())
    assert not (root / "ignored.txt").exists()
    result = verify_manifest(root)
    assert result["problems"] == [] and result["version"]["dirty"] is False
    assert result["files"] == 3  # accept.sh、tools/x.py、.gitignore

    # 有未 commit 的修改時預設拒絕；--allow-dirty 會標記 dirty，未追蹤的新檔也會進包
    (repo / "tools" / "new.py").write_text("Y = 2\n")
    with pytest.raises(SystemExit):
        bundle(repo / "dist", "gz", allow_dirty=False, root=repo)
    dirty = bundle(repo / "dist", "gz", allow_dirty=True, root=repo)
    assert dirty.name.endswith("-dirty.tar.gz")
    with tarfile.open(dirty) as tar:
        assert any(name.endswith("tools/new.py") for name in tar.getnames())


def test_example_configs_load():
    for name in ("configs/m0.a100.example.toml", "configs/m0.h100.example.toml"):
        cfg = load_config(name)
        for server in cfg["servers"]:
            assert cfg["models"][server["model"]]["served_name"]
            # recipe 規定的 parser 旗標不能漏
            assert "--reasoning-parser" in server["cmd"] and "--tool-call-parser" in server["cmd"]
            # 對外的模型名稱要和設定檔一致，否則 smoke、bench、fixture 都會打到不存在的模型
            served = server["cmd"][server["cmd"].index("--served-model-name") + 1]
            assert served == cfg["models"][server["model"]]["served_name"]
            # 每個組合自己的 container 名稱，stop 與清理的對象要一致
            container = server["cmd"][server["cmd"].index("--name") + 1]
            assert container == f"m0-{server['name']}"
            assert server["stop_cmd"][-1] == container == server["pre_cmd"][-1]
            # preflight 用 image 欄位確認 image 已經載入；它必須就是 cmd 實際用的那一個
            assert server["image"] in server["cmd"] and server["image"].startswith(
                "vllm/vllm-openai:"
            )


def test_config_validation(tmp_path):
    def write(text: str):
        path = tmp_path / "c.toml"
        path.write_text(text)
        return path

    with pytest.raises(ConfigError, match="找不到設定檔"):
        load_config(tmp_path / "missing.toml")
    with pytest.raises(ConfigError, match=r"\[run\]"):
        load_config(write('[models.a]\npath="x"\nserved_name="y"\n'))
    base = '[run]\ngpu_label="g"\nwork_dir="w"\n[models.a]\npath="x"\nserved_name="y"\n'
    with pytest.raises(ConfigError, match="不在"):
        load_config(write(base + '[[servers]]\nname="s"\nmodel="zzz"\nbase_url="u"\ncmd=["x"]\n'))
    server = '[[servers]]\nname="s"\nmodel="a"\nbase_url="u"\ncmd=["x"]\n'
    with pytest.raises(ConfigError, match="不可重複"):
        load_config(write(base + server + server))
    assert load_config(write(base + server))["servers"][0]["name"] == "s"
    # 打錯字的 steps、不是陣列的指令、不認得的 dtype：一開始就擋下來，不要等跑完 bench 才出錯
    with pytest.raises(ConfigError, match="steps"):
        load_config(write(base + server + 'steps = ["smoke", "fixture"]\n'))
    with pytest.raises(ConfigError, match="stop_cmd"):
        load_config(write(base + server + 'stop_cmd = "docker stop x"\n'))
    with pytest.raises(ConfigError, match="dtypes"):
        load_config(write(base + '[models.a.golden]\ndtypes = ["fp16"]\n'))


def test_sha256_list_formats():
    from tools.accept.preflight import parse_sha256_list

    a, b = "a" * 64, "B" * 64
    text = (
        f"{a}  model-00001.safetensors\n{b} *sub/dir/model-00002.safetensors\n\nnot a hash line\n"
    )
    assert parse_sha256_list(text) == {
        "model-00001.safetensors": a,
        "model-00002.safetensors": b.lower(),
    }


def test_prompt_set_is_fixed():
    assert len(PROMPTS) == 20
    assert {p.kind for p in PROMPTS} == {"raw", "chat"}
    assert {p.thinking for p in PROMPTS} == {"default", "off", "low"}
    by_id = {p.id: p for p in PROMPTS}
    for pid in LONG_PROMPT_IDS:
        prompt = by_id[pid]
        text = prompt.text or prompt.messages[0]["content"]
        # 每 token 最多算 4.5 個字元，也要超過 QSA 的 2,048 token
        assert len(text) / 4.5 > 2048


def test_home_is_expanded_in_paths_that_are_read(tmp_path, monkeypatch):
    from pathlib import Path

    from tools.common.config import load_config

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(
        '[run]\ngpu_label = "x"\nwork_dir = "~/w"\nextra_mounts = ["~/m"]\n\n'
        '[models.a]\npath = "~/model"\nserved_name = "a"\nexpected_sha256_file = "~/s.txt"\n\n'
        '[models.a.golden]\ntokenizer_path = "~/tok"\n'
    )
    cfg = load_config(cfg_path)
    home = str(Path(tmp_path))
    model = cfg["models"]["a"]
    assert cfg["run"]["work_dir"] == f"{home}/w"
    assert cfg["run"]["extra_mounts"] == [f"{home}/m"]
    assert model["path"] == f"{home}/model"
    assert model["expected_sha256_file"] == f"{home}/s.txt"
    assert model["golden"]["tokenizer_path"] == f"{home}/tok"
