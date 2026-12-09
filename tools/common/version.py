"""程式碼版本識別：VERSION 檔與 MANIFEST.sha256。

GPU 環境沒有 git，所以 `make bundle` 會把 commit、dirty 旗標與檔案雜湊寫進
VERSION，報告再引用它。對不上 VERSION 的報告不採用（計畫第 11 節）。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VERSION_FILE = "VERSION"
MANIFEST_FILE = "MANIFEST.sha256"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_manifest(root: Path, rel_paths: list[str]) -> str:
    """回傳 MANIFEST.sha256 的內容：每行 `<sha256>  <相對路徑>`，依路徑排序。"""
    lines = [f"{sha256_file(root / p)}  {p}" for p in sorted(rel_paths)]
    return "\n".join(lines) + "\n"


def verify_manifest(root: Path) -> dict:
    """重算 MANIFEST 內每個檔案的雜湊，並確認 VERSION.tree_sha256 對得上。"""
    version = json.loads((root / VERSION_FILE).read_text())
    manifest_text = (root / MANIFEST_FILE).read_text()
    problems: list[str] = []
    if sha256_text(manifest_text) != version.get("tree_sha256"):
        problems.append("MANIFEST.sha256 的雜湊與 VERSION.tree_sha256 不同")
    lines = [line for line in manifest_text.split("\n") if line]
    for line in lines:
        digest, _, rel = line.partition("  ")
        path = root / rel
        if not path.is_file():
            problems.append(f"缺少檔案：{rel}")
        elif sha256_file(path) != digest:
            problems.append(f"內容被改過：{rel}")
    return {"version": version, "files": len(lines), "problems": problems}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def read_version(root: Path = REPO_ROOT) -> dict:
    """優先讀 VERSION（bundle 內）；沒有的話從 git 取（開發機）。兩者都沒有就標成 unknown。"""
    version_path = root / VERSION_FILE
    if version_path.is_file():
        return json.loads(version_path.read_text()) | {"source": "VERSION"}
    try:
        commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain"))
        return {"commit": commit, "dirty": dirty, "tree_sha256": None, "source": "git"}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "dirty": True, "tree_sha256": None, "source": "none"}


def short_commit(version: dict) -> str:
    commit = version.get("commit", "unknown")
    tag = commit[:12] if commit != "unknown" else "unknown"
    return f"{tag}-dirty" if version.get("dirty") else tag
