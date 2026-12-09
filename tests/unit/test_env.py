"""環境包（Docker image）相關的邏輯：掛載清單、preflight、run-in-env.sh。

這裡沒有真的 Docker。`docker` 指令用一支替身腳本代替，所以測到的是「我們傳給 docker 的參數對不對」，
不是 Docker 本身的行為。真正在容器裡跑的流程要另外實測。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT, fake_server_cmd, free_port
from tools.accept.__main__ import _chown_to_host_user
from tools.accept.mounts import collect
from tools.accept.mounts import main as mounts_main
from tools.accept.preflight import check_docker, check_env, check_weights
from tools.common.config import ConfigError, load_config

# `docker` 的替身。依子指令決定行為，並把兩次 `docker run` 的參數（一行一個）分別寫到
# $STUB_LOG.mounts（讀設定檔那次）與 $STUB_LOG（真正啟動驗收那次）。
STUB = r"""#!/usr/bin/env bash
case "$1" in
  version)
    [ "${STUB_DAEMON:-up}" = "up" ] || { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
    echo "28.3.2 27.0.1" ;;
  image)
    # docker image inspect <name>
    case " ${STUB_IMAGES:-} " in *" $3 "*) exit 0 ;; *) exit 1 ;; esac ;;
  ps)
    # 帶 --filter 的是「上一趟留下來的 vLLM 容器」，不帶的是「同名的驗收容器」
    if printf '%s\n' "$@" | grep -qx -- "--filter"; then
      printf '%s\n' ${STUB_LEFTOVER:-}
    else
      printf '%s\n' ${STUB_RUNNING:-}
    fi ;;
  run)
    if printf '%s\n' "$@" | grep -qx "tools.accept.mounts"; then
      printf '%s\n' "$@" > "$STUB_LOG.mounts"
      # 模擬「在容器裡讀設定檔」：用本機的 Python 在同一個工作目錄執行同一支程式
      while [ "$1" != "tools.accept.mounts" ]; do shift; done
      shift
      exec "$STUB_PYTHON" -m tools.accept.mounts "$@"
    fi
    printf '%s\n' "$@" > "$STUB_LOG"
    exit "${STUB_EXIT:-0}" ;;
  *)
    echo "stub docker: unexpected $*" >&2; exit 99 ;;
esac
"""


@pytest.fixture
def stub_docker(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(STUB)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STUB_PYTHON", sys.executable)
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "docker-run.args"))
    return tmp_path / "docker-run.args"


def _config(
    tmp_path: Path, extra_run: str = "", model_extra: str = "", where: Path | None = None
) -> Path:
    model = tmp_path / "models" / "tiny"
    model.mkdir(parents=True, exist_ok=True)
    path = (where or tmp_path) / "c.toml"
    path.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = "{tmp_path / "work"}"\n{extra_run}'
        f'[models.tiny]\npath = "{model}"\nserved_name = "x"\n{model_extra}'
    )
    return path


# ---------------------------------------------------------------- 掛載清單


def test_mounts_list_weights_read_only_and_work_dir_writable(tmp_path):
    cfg = load_config(_config(tmp_path))
    assert collect(cfg) == [
        ("ro", str(tmp_path / "models" / "tiny")),
        ("rw", str(tmp_path / "work")),
    ]


def test_mounts_skip_paths_inside_the_bundle_and_add_extras(tmp_path):
    extra = tmp_path / "hf-cache"
    sums = tmp_path / "sums" / "tiny.sha256"
    config = _config(
        tmp_path,
        extra_run=f'report_dir = "reports"\nextra_mounts = ["{extra}"]\n',
        model_extra=f'expected_sha256_file = "{sums}"\n',
    )
    cfg = load_config(config)
    mounts = {path: mode for mode, path in collect(cfg)}
    # report_dir 是相對路徑，落在程式碼包裡，整個程式碼包本來就會掛進去
    assert not any(path.endswith("/reports") for path in mounts)
    assert mounts[str(extra)] == "ro" and mounts[str(sums)] == "ro"
    # 程式碼包以外的 report_dir 要可寫
    cfg["run"]["report_dir"] = str(tmp_path / "out")
    assert {p: m for m, p in collect(cfg)}[str(tmp_path / "out")] == "rw"
    # 同一個路徑同時是 ro 與 rw 時用 rw
    cfg["run"]["extra_mounts"] = [cfg["run"]["work_dir"]]
    assert {p: m for m, p in collect(cfg)}[cfg["run"]["work_dir"]] == "rw"


def test_report_dir_from_the_command_line_is_mounted(tmp_path, capsys):
    """--report-dir 指到程式碼包外面時要掛進去，否則報告寫在容器裡，容器結束就消失。"""
    config = _config(tmp_path, extra_run=f'report_dir = "{tmp_path / "from-config"}"\n')
    out = tmp_path / "from-cli"
    assert mounts_main(["--config", str(config), "--report-dir", str(out), "--only", "golden"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert f"rw\t{out}" in lines
    assert not any(
        "from-config" in line for line in lines
    )  # 命令列的優先，和 tools.accept 的解析順序相同
    assert mounts_main(["--config", str(config)]) == 0
    assert f"rw\t{tmp_path / 'from-config'}" in capsys.readouterr().out.splitlines()


def test_mounts_cli(tmp_path, capsys):
    config = _config(tmp_path)
    assert (
        mounts_main(["--config", str(config), "--only", "golden"]) == 0
    )  # accept 的其他參數要能忽略
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [f"ro\t{tmp_path / 'models' / 'tiny'}", f"rw\t{tmp_path / 'work'}"]
    assert mounts_main(["--config", str(tmp_path / "nope.toml")]) == 2


# ---------------------------------------------------------------- preflight


def test_check_env_compares_the_lock_hash(tmp_path):
    (tmp_path / "uv.lock").write_text("lock v1\n")
    marker = tmp_path / "marker"
    assert check_env(tmp_path, marker)[0] == "skip"  # 不在環境包裡
    marker.write_text(hashlib.sha256(b"lock v1\n").hexdigest() + "\n")
    assert check_env(tmp_path, marker)[0] == "pass"
    (tmp_path / "uv.lock").write_text("lock v2\n")
    status, detail = check_env(tmp_path, marker)
    assert status == "fail" and "重建環境包" in detail["error"]


def _server(cmd: list[str], image: str | None = None) -> dict:
    return {"name": "s", "cmd": cmd} | ({"image": image} if image else {})


def test_check_docker_requires_the_images_to_be_loaded(stub_docker, monkeypatch):
    servers = [_server(["docker", "run", "vllm/vllm-openai:qwen4"], "vllm/vllm-openai:qwen4")]
    monkeypatch.setenv("STUB_IMAGES", "vllm/vllm-openai:qwen4 other:1")
    status, detail = check_docker(servers)
    assert status == "pass"
    assert (detail["client_version"], detail["server_version"]) == ("28.3.2", "27.0.1")
    assert detail["images"] == ["vllm/vllm-openai:qwen4"] and detail["missing_images"] == []

    # image 沒有載入：在 preflight 就擋下來，不要讓它變成「vLLM 啟動失敗」
    monkeypatch.setenv("STUB_IMAGES", "other:1")
    status, detail = check_docker(servers)
    assert status == "fail" and detail["missing_images"] == ["vllm/vllm-openai:qwen4"]


def test_check_docker_other_cases(stub_docker, monkeypatch):
    assert check_docker([_server(["vllm", "serve", "x"])])[0] == "skip"
    assert check_docker([])[0] == "skip"
    # 沒有 image 欄位：連得到 daemon 就通過，但要標出哪些組合沒有被檢查
    status, detail = check_docker([_server(["docker", "run", "img"])])
    assert status == "pass" and detail["servers_without_image_field"] == ["s"]
    # 連不到 daemon（例如容器裡沒有掛 docker.sock）
    monkeypatch.setenv("STUB_DAEMON", "down")
    status, detail = check_docker([_server(["docker", "run", "img"], "img")])
    assert status == "fail" and "docker.sock" in detail["error"]
    # 根本沒有 docker 指令
    monkeypatch.setenv("PATH", "/nonexistent")
    assert "找不到 docker" in check_docker([_server(["docker", "run", "img"])])[1]["error"]


def test_image_field_must_match_the_command(tmp_path):
    config = _config(tmp_path)
    server = '[[servers]]\nname = "s"\nmodel = "tiny"\nbase_url = "http://x"\ncmd = ["docker", "run", "img:1"]\n'
    config.write_text(config.read_text() + server + 'image = "img:2"\n')
    with pytest.raises(ConfigError, match="沒有出現在 cmd 裡"):
        load_config(config)
    config.write_text(config.read_text().replace('image = "img:2"', 'image = "img:1"'))
    assert load_config(config)["servers"][0]["image"] == "img:1"


def test_broken_weight_symlinks_are_reported(tmp_path):
    """權重是指向別處的 symlink，而那個目錄沒有掛進容器：要說清楚，不要讓它變成奇怪的例外。"""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3_5"}')
    (model / "model-00001-of-00001.safetensors").symlink_to(tmp_path / "blobs" / "missing")
    status, detail = check_weights("m", {"path": str(model)}, tmp_path, do_hash=True)
    assert status == "fail" and detail["broken_symlinks"] == ["model-00001-of-00001.safetensors"]
    assert "extra_mounts" in detail["error"]


def test_hf_cache_layout_points_at_extra_mounts(tmp_path):
    """HF cache 的 snapshot 結構連 config.json 都是 symlink；斷掉時要給同樣的提示，不是「沒有 config.json」。"""
    model = tmp_path / "snapshot"
    model.mkdir()
    (model / "config.json").symlink_to(tmp_path / "blobs" / "abc")
    status, detail = check_weights("m", {"path": str(model)}, tmp_path, do_hash=False)
    assert status == "fail" and detail["broken_symlinks"] == ["config.json"]
    assert "extra_mounts" in detail["error"]


def test_reports_are_handed_back_to_the_host_user(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "report.json").write_text("{}")
    calls = []
    monkeypatch.setattr(
        os, "chown", lambda path, uid, gid, **kw: calls.append((Path(path).name, uid, gid))
    )

    # 不是 root、或沒有傳 HOST_UID：什麼都不做
    monkeypatch.setenv("HOST_UID", "1234")
    monkeypatch.setenv("HOST_GID", "5678")
    monkeypatch.setattr(os, "geteuid", lambda: 501)
    _chown_to_host_user(tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.delenv("HOST_UID")
    _chown_to_host_user(tmp_path)
    assert calls == []

    # 容器裡（root）而且有傳：目錄本身與底下每個檔案都改
    monkeypatch.setenv("HOST_UID", "1234")
    _chown_to_host_user(tmp_path)
    assert sorted(calls) == [
        ("report.json", 1234, 5678),
        ("sub", 1234, 5678),
        (tmp_path.name, 1234, 5678),
    ]


# ---------------------------------------------------------------- run-in-env.sh


@pytest.fixture
def bundle(tmp_path):
    """一個最小的程式碼包：run-in-env.sh、uv.lock、configs/。tools 套件用 PYTHONPATH 指回 repo。"""
    root = tmp_path / "bundle"
    (root / "configs").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "run-in-env.sh", root / "run-in-env.sh")
    shutil.copy2(REPO_ROOT / "uv.lock", root / "uv.lock")
    # unix socket 的路徑長度有上限，pytest 的 tmp_path 太長，所以放在 /tmp 底下
    sock_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="llm-engine-test-"))
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(sock_dir / "docker.sock"))
    yield root, sock_dir / "docker.sock"
    sock.close()
    shutil.rmtree(sock_dir, ignore_errors=True)


def _run_wrapper(bundle, *args: str, **env: str) -> subprocess.CompletedProcess:
    root, sock = bundle
    base = {"PYTHONPATH": str(REPO_ROOT), "DOCKER_SOCK": str(sock), "STUB_IMAGES": _lock_tag()}
    return subprocess.run(
        [str(root / "run-in-env.sh"), *args],
        capture_output=True, text=True, env=os.environ | base | env, timeout=60, check=False,
    )  # fmt: skip


def _lock_tag() -> str:
    return "llm-engine-env:" + hashlib.sha256((REPO_ROOT / "uv.lock").read_bytes()).hexdigest()[:12]


def _values_after(args: list[str], flag: str) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == flag]


def test_wrapper_builds_the_docker_run_command(stub_docker, bundle, tmp_path):
    root, sock = bundle
    _config(tmp_path, where=root / "configs")
    result = _run_wrapper(bundle, "--config", "configs/c.toml", "--only", "golden", STUB_EXIT="7")
    assert result.returncode == 7, result.stderr  # accept 的 exit code 要原樣傳回來
    model, work, here = (
        str(tmp_path / "models" / "tiny"),
        str(tmp_path / "work"),
        str(root.resolve()),
    )

    # 第一次 docker run：用環境包讀設定檔。程式碼包要掛進去、工作目錄要在那裡，相對的 --config 才找得到
    first = Path(f"{stub_docker}.mounts").read_text().splitlines()
    assert first[0] == "run" and _values_after(first, "-v") == [f"{here}:{here}"]
    assert _values_after(first, "-w") == [here]
    tail = first[first.index(_lock_tag()) :]
    assert tail == [
        _lock_tag(),
        "python",
        "-m",
        "tools.accept.mounts",
        "--config",
        "configs/c.toml",
        "--only",
        "golden",
    ]

    # 第二次 docker run：真正啟動驗收
    args = stub_docker.read_text().splitlines()
    assert args[0] == "run" and "--rm" in args and "--init" in args
    assert _values_after(args, "--gpus") == ["all"]
    assert _values_after(args, "--network") == ["host"]
    assert _values_after(args, "--name") == ["llm-engine-accept"]
    assert _values_after(args, "--stop-timeout") == ["300"]  # docker stop 預設 10 秒，不夠收尾
    volumes = _values_after(args, "-v")
    # accept 要能叫主機的 Docker 啟動 vLLM；容器裡的 docker CLI 找的是 /var/run/docker.sock
    assert f"{sock}:/var/run/docker.sock" in volumes
    # 主機路徑與容器內路徑相同：權重唯讀、work_dir 可寫、程式碼包整個掛進去
    assert f"{model}:{model}:ro" in volumes and f"{work}:{work}:rw" in volumes
    assert f"{here}:{here}" in volumes and _values_after(args, "-w") == [here]
    assert Path(work).is_dir()  # 可寫的目錄不存在時先建好，否則 Docker 會用 root 建
    assert _values_after(args, "-e") == [
        f"HOST_UID={os.getuid()}",
        f"HOST_GID={os.getgid()}",
        "LLM_ENGINE_IGNORE_SIGHUP=1",  # 容器裡忽略 SIGHUP，SSH 斷線不中止驗收
    ]
    # 環境包的 tag 來自 uv.lock；之後是原樣傳給 accept 的參數
    tail = args[args.index(_lock_tag()) :]
    assert tail == [_lock_tag(), "./accept.sh", "--config", "configs/c.toml", "--only", "golden"]


def test_wrapper_options(stub_docker, bundle, tmp_path):
    root, _ = bundle
    _config(tmp_path, where=root / "configs")
    out = tmp_path / "reports-outside"
    result = _run_wrapper(
        bundle, f"--config={root / 'configs' / 'c.toml'}", "--report-dir", str(out),
        STUB_IMAGES="custom:env", ENV_IMAGE="custom:env", ENV_GPUS="none", SUDO_UID="4242", SUDO_GID="4343",
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    args = stub_docker.read_text().splitlines()
    assert "--gpus" not in args and "custom:env" in args  # 沒有 GPU 的機器上試跑
    # 程式碼包外面的 --report-dir 要掛進去並先建好
    assert f"{out}:{out}:rw" in _values_after(args, "-v") and out.is_dir()
    # 用 sudo 執行時，報告要還給原本的使用者
    assert _values_after(args, "-e")[:2] == ["HOST_UID=4242", "HOST_GID=4343"]


def test_wrapper_refuses_to_start_when_something_is_wrong(stub_docker, bundle, tmp_path):
    root, _ = bundle
    _config(tmp_path, where=root / "configs")
    outside = _config(tmp_path)

    def refused(*args: str, **env: str) -> str:
        result = _run_wrapper(bundle, *args, **env)
        assert result.returncode == 2, (result.returncode, result.stderr)
        return result.stderr

    ok = ("--config", "configs/c.toml")
    assert "用法" in refused()
    assert "找不到設定檔" in refused("--config", "configs/nope.toml")
    # 設定檔在程式碼包外面：容器裡讀不到，要在主機上就說清楚
    assert "必須放在程式碼包裡" in refused("--config", str(outside))
    # 連不到 Docker：要看得到 Docker 自己的錯誤訊息，而不是叫人去 docker load
    stderr = refused(*ok, STUB_DAEMON="down")
    assert "Cannot connect to the Docker daemon" in stderr and "連不到 Docker daemon" in stderr
    assert "不是 socket" in refused(*ok, DOCKER_SOCK=str(tmp_path / "no.sock"))
    # 環境包沒有載入
    stderr = refused(*ok, STUB_IMAGES="")
    assert "找不到環境包 image" in stderr and _lock_tag() in stderr
    # 已經有一個同名的容器（執行中或已停止）
    assert "已經有一個" in refused(*ok, STUB_RUNNING="llm-engine-accept")
    # 上一趟被強制終止，留下還在跑的 vLLM 容器
    stderr = refused(*ok, STUB_LEFTOVER="m0-vllm-qwen4-fp8-recipe other-container")
    assert "docker rm -f m0-vllm-qwen4-fp8-recipe" in stderr and "other-container" not in stderr
    # 設定檔指到的權重目錄不存在
    (tmp_path / "models" / "tiny").rmdir()
    assert "路徑不存在" in refused(*ok)
    assert not stub_docker.exists()  # 以上都不該真的啟動驗收的容器


# ---------------------------------------------------------------- 訊號


def test_sighup_is_left_ignored_when_started_under_nohup(tmp_path, tiny_qwen3_8):
    """用 nohup 啟動時 SIGHUP 是被忽略的；程式不能把它接回來，否則 SSH 斷線仍然會中止整趟。"""
    port = free_port()
    config = tmp_path / "c.toml"
    config.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = "{tmp_path / "work"}"\nreport_dir = "{tmp_path / "reports"}"\n'
        "[preflight]\nrequire_gpu = false\nhash_weights = false\n"
        f'[models.tiny]\npath = "{tiny_qwen3_8}"\nserved_name = "fake-model"\n'
        f'[[servers]]\nname = "never-ready"\nmodel = "tiny"\nbase_url = "http://127.0.0.1:{port}"\n'
        f"poll_interval_s = 0.1\nready_timeout_s = 120\ncmd = {fake_server_cmd(port, '--ready-after', '999')!r}\n".replace(
            "'", '"'
        )
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "tools.accept", "--config", str(config)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),  # nohup 做的事
    )  # fmt: skip

    def port_open() -> bool:
        with socket.socket() as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", port)) == 0

    try:
        deadline = time.time() + 30
        while not port_open():
            assert time.time() < deadline and process.poll() is None, "假 server 沒有啟動"
            time.sleep(0.1)
        process.send_signal(signal.SIGHUP)
        time.sleep(1.0)
        assert process.poll() is None, "SIGHUP 不該中止用 nohup 啟動的驗收"
        # SIGTERM 仍然要能中止，而且要收尾：關掉自己啟動的 server、留下部分報告
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=30)
        assert process.returncode == 130, output
        assert "被中斷（SIGTERM）" in output and not port_open()
        (partial,) = (tmp_path / "reports").glob("report-*.json")
        assert '"partial": true' in partial.read_text()
    finally:
        if process.poll() is None:
            process.kill()


def test_sighup_is_ignored_inside_the_env_container(tmp_path, tiny_qwen3_8):
    """環境包的容器裡，SIGHUP 代表主機那邊的連線斷了；跑了幾個小時的驗收不該因此中止。"""
    port = free_port()
    config = tmp_path / "c.toml"
    cmd = str(fake_server_cmd(port, "--ready-after", "999")).replace("'", '"')
    config.write_text(
        f'[run]\ngpu_label = "cpu"\nwork_dir = "{tmp_path / "work"}"\nreport_dir = "{tmp_path / "reports"}"\n'
        "[preflight]\nrequire_gpu = false\nhash_weights = false\n"
        f'[models.tiny]\npath = "{tiny_qwen3_8}"\nserved_name = "fake-model"\n'
        f'[[servers]]\nname = "never-ready"\nmodel = "tiny"\nbase_url = "http://127.0.0.1:{port}"\n'
        f"poll_interval_s = 0.1\nready_timeout_s = 120\ncmd = {cmd}\n"
    )
    # run-in-env.sh 會設這個變數；這裡沒有用 nohup，SIGHUP 的處置是預設值
    process = subprocess.Popen(
        [sys.executable, "-m", "tools.accept", "--config", str(config)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=os.environ | {"LLM_ENGINE_IGNORE_SIGHUP": "1"},
    )  # fmt: skip

    def port_open() -> bool:
        with socket.socket() as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", port)) == 0

    try:
        deadline = time.time() + 30
        while not port_open():
            assert time.time() < deadline and process.poll() is None, "假 server 沒有啟動"
            time.sleep(0.1)
        process.send_signal(signal.SIGHUP)
        time.sleep(1.0)
        assert process.poll() is None, "容器裡的驗收不該被 SIGHUP 中止"
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=30)
        assert process.returncode == 130 and "被中斷（SIGTERM）" in output and not port_open()
    finally:
        if process.poll() is None:
            process.kill()
