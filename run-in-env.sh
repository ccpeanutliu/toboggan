#!/usr/bin/env bash
# 在環境包（Docker image）裡執行驗收：./run-in-env.sh --config configs/<你的設定>.toml [accept 的其他參數]
#
# 這支腳本在主機上執行，做三件事：
#   1. 找到和這個程式碼包的 uv.lock 對應的環境包 image（llm-engine-env:<uv.lock 的 sha256 前 12 碼>）。
#   2. 讀設定檔，把權重、work_dir 等路徑以「主機路徑 = 容器內路徑」的方式掛進去。
#      路徑必須相同：accept 在容器裡叫主機的 Docker 啟動 vLLM，設定檔裡 vLLM 的 -v 參數寫的是主機路徑。
#   3. 在容器裡執行 ./accept.sh，並掛上 /var/run/docker.sock，讓它能啟動與關閉 vLLM 的容器。
#
# 設定檔必須放在程式碼包裡（例如 configs/），因為容器只看得到程式碼包與設定檔列出的路徑。
#
# 環境變數：
#   ENV_IMAGE  指定環境包 image，預設依 uv.lock 推算
#   ENV_GPUS   傳給 docker run --gpus 的值，預設 all；設成 none 表示不帶 --gpus（沒有 GPU 的機器上試跑用）
#   DOCKER_SOCK  主機上 Docker socket 的路徑，預設 /var/run/docker.sock
#
# 一趟要跑好幾個小時，建議在 tmux 或 screen 裡執行，才看得到完整的輸出。
# 終端機或 SSH 連線斷掉不會中止驗收：容器裡的 accept 會忽略 SIGHUP，驗收的容器繼續跑。
# 這時輸出改用 docker logs -f llm-engine-accept 看，報告照樣寫在 reports/。
#
# 要中止執行中的驗收：按 Ctrl-C，或在別的視窗執行 docker stop -t 300 llm-engine-accept
# （它需要時間關掉 vLLM 並寫出部分報告；不加 -t 的話 10 秒後就會被強制終止）
set -euo pipefail
cd "$(dirname "$0")"
BUNDLE="$PWD"
NAME="llm-engine-accept"
# 主機上 Docker socket 的位置。容器裡一律掛在 /var/run/docker.sock（docker CLI 預設找的地方）。
SOCK="${DOCKER_SOCK:-/var/run/docker.sock}"

die() {
  echo "$*" >&2
  exit 2
}

[ -f uv.lock ] || die "程式碼包裡沒有 uv.lock，無法決定要用哪個環境包。"
if command -v sha256sum >/dev/null 2>&1; then
  LOCK=$(sha256sum uv.lock | cut -c1-12)
else
  LOCK=$(shasum -a 256 uv.lock | cut -c1-12)
fi
IMAGE="${ENV_IMAGE:-llm-engine-env:${LOCK}}"
GPUS="${ENV_GPUS:-all}"

# 設定檔要在程式碼包裡，容器裡才讀得到
CONFIG=""
prev=""
for arg in "$@"; do
  case "$arg" in
    --config=*) CONFIG="${arg#--config=}" ;;
  esac
  if [ "$prev" = "--config" ]; then CONFIG="$arg"; fi
  prev="$arg"
done
[ -n "$CONFIG" ] || die "用法：./run-in-env.sh --config configs/<你的設定>.toml [accept 的其他參數]"
case "$CONFIG" in
  /*) CONFIG_ABS="$CONFIG" ;;
  *) CONFIG_ABS="${BUNDLE}/${CONFIG}" ;;
esac
[ -f "$CONFIG_ABS" ] || die "找不到設定檔：${CONFIG_ABS}"
CONFIG_DIR=$(cd "$(dirname "$CONFIG_ABS")" && pwd -P)
case "${CONFIG_DIR}/" in
  "$(pwd -P)"/*) ;;
  *) die "設定檔必須放在程式碼包裡（例如 configs/）。${CONFIG_ABS} 在程式碼包外面，容器裡讀不到。" ;;
esac

# 先確認連得到 Docker，錯誤訊息原樣印出來（不在 docker 群組、daemon 沒開等）
if ! docker version --format '{{.Server.Version}}' >/dev/null; then
  die "連不到 Docker daemon，見上面的錯誤訊息。"
fi
# socket 不存在時，-v 會讓 Docker 在主機上建一個同名的目錄
[ -S "$SOCK" ] || die "${SOCK} 不存在或不是 socket。rootless Docker 或遠端的 Docker 不適用這支腳本。"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "找不到環境包 image：${IMAGE}" >&2
  echo "先載入環境包：zstd -dc llm-engine-env-${LOCK}-amd64.tar.zst | docker load" >&2
  die "這個程式碼包的 uv.lock 對應的 tag 是 ${LOCK}；tag 不同代表環境包是用別的 uv.lock 建的，要重建。"
fi
# -a：已經停止但還沒移除的同名容器也會讓 docker run 失敗
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  die "已經有一個 ${NAME} 容器。還在執行的話等它結束，或 docker stop -t 300 ${NAME}；已經停止的話 docker rm ${NAME}。"
fi
# 上一趟被強制終止時，它啟動的 vLLM 容器會留下來，繼續佔著 port 與 GPU
LEFTOVER=$(docker ps --filter "name=m0-" --format '{{.Names}}' | grep '^m0-' | tr '\n' ' ' || true)
if [ -n "${LEFTOVER// /}" ]; then
  die "有上一趟留下來、還在執行的容器：${LEFTOVER}。先移除：docker rm -f ${LEFTOVER}"
fi

# 用環境包本身讀設定檔（主機上不一定有 Python 3.12），算出要掛載的路徑。每行是「ro 或 rw、tab、路徑」。
MOUNTS=$(docker run --rm -v "$BUNDLE":"$BUNDLE" -w "$BUNDLE" "$IMAGE" python -m tools.accept.mounts "$@") \
  || die "讀不到設定檔裡的路徑，見上面的錯誤訊息。"

args=()
while IFS=$'\t' read -r mode path; do
  [ -n "$path" ] || continue
  if [ "$mode" = "rw" ]; then
    mkdir -p "$path"
  elif [ ! -e "$path" ]; then
    die "設定檔指到的路徑不存在：${path}"
  fi
  args+=(-v "$path:$path:$mode")
done <<EOT
$MOUNTS
EOT

gpu_args=()
if [ "$GPUS" != "none" ]; then
  gpu_args=(--gpus "$GPUS")
fi

# 用 sudo 執行時，報告的擁有者要改回原本的使用者，不是 root
HOST_UID="${SUDO_UID:-$(id -u)}"
HOST_GID="${SUDO_GID:-$(id -g)}"

# exec：送給這支腳本的訊號會由 docker CLI 轉給容器裡的 accept。SIGTERM 與 SIGINT 會讓它關掉
# 自己啟動的 vLLM 並留下部分報告；SIGHUP 會被忽略（見檔頭的說明）。
# --stop-timeout：docker stop 預設只等 10 秒就強制終止，不夠 accept 收尾。
# ${arr[@]+"${arr[@]}"}：舊版 bash 在 set -u 之下展開空陣列會報錯。
exec docker run --rm --init --name "$NAME" --stop-timeout 300 \
  ${gpu_args[@]+"${gpu_args[@]}"} \
  --network host --ipc=host \
  -v "$SOCK":/var/run/docker.sock \
  -v "$BUNDLE":"$BUNDLE" -w "$BUNDLE" \
  ${args[@]+"${args[@]}"} \
  -e HOST_UID="$HOST_UID" -e HOST_GID="$HOST_GID" -e LLM_ENGINE_IGNORE_SIGHUP=1 \
  "$IMAGE" ./accept.sh "$@"
