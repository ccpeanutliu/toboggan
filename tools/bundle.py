"""產生送進 GPU 環境的程式碼包：dist/engine-<commit>.tar.zst 與 .sha256。

GPU 環境網路隔離、沒有 git，所以包裡放 VERSION（commit、dirty 旗標、tree sha256）與
MANIFEST.sha256（每個檔案的雜湊）。accept 的 preflight 會重算一次，報告再引用 VERSION。

包的內容是工作目錄裡「已追蹤加上未追蹤但沒被 .gitignore 排除」的檔案。工作目錄有未 commit 的修改時
dirty 會是 true，這種包只適合試跑；正式驗收要用乾淨的 commit。

  python -m tools.bundle [--out dist] [--compress zst|gz] [--allow-dirty]
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from tools.common.version import (
    MANIFEST_FILE,
    REPO_ROOT,
    VERSION_FILE,
    build_manifest,
    sha256_file,
    sha256_text,
    short_commit,
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """不把開發機的使用者名稱與 uid 帶進包裡。"""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def bundle(out_dir: Path, compress: str, allow_dirty: bool, root: Path = REPO_ROOT) -> Path:
    try:
        commit = _git(root, "rev-parse", "HEAD").strip()
    except subprocess.CalledProcessError:
        raise SystemExit("還沒有任何 commit，無法打包。先 commit 再執行 make bundle。") from None
    dirty = bool(_git(root, "status", "--porcelain").strip())
    if dirty and not allow_dirty:
        raise SystemExit(
            "工作目錄有未 commit 的修改。先 commit，或用 --allow-dirty 產生試跑用的包。"
        )
    files = [
        f
        for f in _git(root, "ls-files", "-co", "--exclude-standard", "-z").split("\0")
        if f and (root / f).is_file() and f not in (VERSION_FILE, MANIFEST_FILE)
    ]
    manifest = build_manifest(root, files)
    version = {
        "commit": commit,
        "dirty": dirty,
        "tree_sha256": sha256_text(manifest),
        "files": len(files),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    stem = f"engine-{short_commit(version)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / f"{stem}.tar"
    with tarfile.open(tar_path, "w") as tar:
        for f in sorted(files):
            tar.add(root / f, arcname=f"{stem}/{f}", filter=_anonymous)
        _add_bytes(tar, f"{stem}/{MANIFEST_FILE}", manifest.encode())
        _add_bytes(tar, f"{stem}/{VERSION_FILE}", (json.dumps(version, indent=1) + "\n").encode())
    if compress == "zst":
        subprocess.run(["zstd", "-q", "-19", "--rm", "-f", str(tar_path)], check=True)
        final = tar_path.with_suffix(".tar.zst")
    else:
        subprocess.run(["gzip", "-9", "-f", str(tar_path)], check=True)
        final = tar_path.with_suffix(".tar.gz")
    digest = sha256_file(final)
    Path(str(final) + ".sha256").write_text(f"{digest}  {final.name}\n")
    print(
        f"{final}  ({final.stat().st_size} bytes, {len(files)} 個檔案, commit {commit[:12]}, dirty={dirty})"
    )
    print(f"sha256 {digest}")
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.bundle")
    parser.add_argument("--out", default="dist")
    parser.add_argument(
        "--compress", choices=("zst", "gz"), default="zst", help="GPU 環境沒有 zstd 時改用 gz"
    )
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    bundle(REPO_ROOT / args.out, args.compress, args.allow_dirty)
    return 0


if __name__ == "__main__":
    sys.exit(main())
