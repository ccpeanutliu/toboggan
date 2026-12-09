"""讀 M0 的 TOML 設定檔。

權重、golden、tokenizer 的路徑全部由設定檔指定，程式裡不寫死（計畫第 11 節的離線執行規則）。
"""

from __future__ import annotations

import tomllib
from pathlib import Path

SERVER_STEPS = ("smoke", "bench", "fixtures")
GOLDEN_DTYPES = ("bf16", "fp32")


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"找不到設定檔：{path}")
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    run = cfg.get("run")
    if not isinstance(run, dict):
        raise ConfigError("設定檔缺少 [run] 區段")
    for key in ("gpu_label", "work_dir"):
        if not run.get(key):
            raise ConfigError(f"[run] 缺少 {key}")
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise ConfigError("設定檔至少要有一個 [models.<name>]")
    _expand_home(cfg)
    for name, model in models.items():
        for key in ("path", "served_name"):
            if not model.get(key):
                raise ConfigError(f"[models.{name}] 缺少 {key}")
    for i, server in enumerate(cfg.get("servers", [])):
        for key in ("name", "model", "base_url", "cmd"):
            if not server.get(key):
                raise ConfigError(f"[[servers]] 第 {i + 1} 個缺少 {key}")
        name = server["name"]
        if server["model"] not in models:
            raise ConfigError(f"[[servers]] {name} 的 model 不在 [models] 裡")
        # 這些在啟動 server、跑完 bench 之後才會用到；打錯字要在一開始就擋下來
        for key in ("cmd", "stop_cmd", "pre_cmd"):
            value = server.get(key)
            if value is not None and not (
                isinstance(value, list) and value and all(isinstance(v, str) for v in value)
            ):
                raise ConfigError(f"[[servers]] {name} 的 {key} 必須是非空的字串陣列")
        image = server.get("image")
        if image is not None and image not in server["cmd"]:
            # image 欄位是給 preflight 檢查用的；和 cmd 裡實際用的不一樣的話，檢查就沒有意義
            raise ConfigError(f"[[servers]] {name} 的 image（{image}）沒有出現在 cmd 裡")
        unknown = sorted(set(server.get("steps", SERVER_STEPS)) - set(SERVER_STEPS))
        if unknown:
            raise ConfigError(
                f"[[servers]] {name} 的 steps 有不認得的值 {unknown}，只能是 {list(SERVER_STEPS)}"
            )
    for name, model in models.items():
        unknown = sorted(set(model.get("golden", {}).get("dtypes", [])) - set(GOLDEN_DTYPES))
        if unknown:
            raise ConfigError(
                f"[models.{name}.golden] 的 dtypes 有不認得的值 {unknown}，只能是 {list(GOLDEN_DTYPES)}"
            )
    names = [s["name"] for s in cfg.get("servers", [])]
    if len(names) != len(set(names)):
        raise ConfigError("[[servers]] 的 name 不可重複")
    return cfg


def _expand_home(cfg: dict) -> None:
    """路徑開頭的 ~ 換成家目錄，讓開發機的設定檔不必寫死使用者名稱。"""
    run = cfg["run"]
    for key in ("work_dir", "report_dir"):
        if isinstance(run.get(key), str):
            run[key] = str(Path(run[key]).expanduser())
    for value in run.get("extra_mounts", []) or []:
        if not isinstance(value, str):
            raise ConfigError("[run] extra_mounts 必須是字串陣列")
    if isinstance(run.get("extra_mounts"), list):
        run["extra_mounts"] = [str(Path(v).expanduser()) for v in run["extra_mounts"]]
    for model in cfg["models"].values():
        for key in ("path", "expected_sha256_file"):
            if isinstance(model.get(key), str):
                model[key] = str(Path(model[key]).expanduser())
        golden = model.get("golden")
        if isinstance(golden, dict) and isinstance(golden.get("tokenizer_path"), str):
            golden["tokenizer_path"] = str(Path(golden["tokenizer_path"]).expanduser())


def model_config(cfg: dict, name: str) -> dict:
    try:
        return cfg["models"][name]
    except KeyError:
        known = ", ".join(sorted(cfg["models"]))
        raise ConfigError(f"設定檔沒有 [models.{name}]，現有：{known}") from None
