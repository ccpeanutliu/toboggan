#!/usr/bin/env bash
# GPU 環境裡的驗收入口：./accept.sh --config configs/<你的設定>.toml
#
# 先做 preflight（程式碼包雜湊、GPU、套件、離線設定、權重），通過後跑到目前 milestone 為止的所有驗收。
# 單項失敗不中斷，全部跑完後在 reports/ 產生 report-<commit>-<gpu>-<時間>.json 與 .md。
# 執行途中每完成一項就更新 .json，被中斷時也會留下到那時為止的結果。
#
# 用環境包裡的 Python 執行：PYTHON=/path/to/env/bin/python ./accept.sh --config ...
# 一趟要跑好幾個小時，請在 tmux 或 nohup 裡執行。
# 注意：這支腳本會先 cd 到自己所在的目錄，--config 的相對路徑是相對於這個目錄。
set -u
cd "$(dirname "$0")" || exit 2

# 離線規則：不從任何網路位置下載
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# 報告與 log 有中文；locale 不是 UTF-8 的機器上，不設這個會在寫檔時出錯
export PYTHONUTF8=1

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "找不到 Python：${PYTHON}。用 PYTHON=/path/to/python 指定環境包裡的直譯器。" >&2
  exit 2
fi
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
  echo "需要 Python 3.12，$PYTHON 是 $("$PYTHON" -c 'import platform; print(platform.python_version())')。用 PYTHON=/path/to/python 指定環境包裡的直譯器。" >&2
  exit 2
fi
exec "$PYTHON" -m tools.accept "$@"
