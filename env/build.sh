#!/usr/bin/env bash
# 建置環境包，並存成可以送進 GPU 環境的檔案。
#
#   env/build.sh            建 image，存成 dist/llm-engine-env-<lock>-<arch>.tar.zst
#   env/build.sh --no-save  只建 image，不存檔（本機測試用）
#
# 環境變數：
#   PLATFORM  預設 linux/amd64（GPU 環境）。本機測試容器流程時可以用 linux/arm64。
#   COMPRESS  zst（預設）或 gz。GPU 環境沒有 zstd 時用 gz，那邊可以直接 docker load -i <檔案>.tar.gz。
#
# 計畫要求在 Linux x86_64 的機器或 CI 上建。這裡只安裝預編好的 wheel，不編譯任何東西。
#
# 在 GPU 環境裡載入：
#   zstd -dc llm-engine-env-<lock>-amd64.tar.zst | docker load
#   docker load -i llm-engine-env-<lock>-amd64.tar.gz
#
# pipefail：docker save 失敗時不能讓後面的壓縮程式把空輸入壓成一個看起來正常的檔案。
set -euo pipefail
cd "$(dirname "$0")/.."

PLATFORM="${PLATFORM:-linux/amd64}"
COMPRESS="${COMPRESS:-zst}"
case "$COMPRESS" in
  zst | gz) ;;
  *) echo "COMPRESS 只能是 zst 或 gz，收到 ${COMPRESS}" >&2; exit 2 ;;
esac

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

LOCK=$(sha256 uv.lock | cut -c1-12)
TAG="llm-engine-env:${LOCK}"

echo "建置 ${TAG}（${PLATFORM}）"
# --load：builder 是 docker-container driver 時（CI 常見），不加這個 image 不會進到本機，之後 docker save 找不到
docker build --load --platform "$PLATFORM" -f env/Dockerfile -t "$TAG" .
docker image inspect "$TAG" >/dev/null

if [ "${1:-}" = "--no-save" ]; then
  echo "完成：${TAG}（沒有存檔）"
  exit 0
fi

mkdir -p dist
OUT="dist/llm-engine-env-${LOCK}-${PLATFORM#linux/}.tar.${COMPRESS}"
echo "存檔到 ${OUT}（image 有好幾 GB，需要幾分鐘）"
if [ "$COMPRESS" = "zst" ]; then
  docker save "$TAG" | zstd -T0 -6 -q -f -o "$OUT"
  zstd -t -q "$OUT"
else
  docker save "$TAG" | gzip -6 > "$OUT"
  gzip -t "$OUT"
fi
# 含 CUDA 版 torch 的 image 不可能小於 100 MB；小於這個數字代表存檔有問題
BYTES=$(wc -c < "$OUT" | tr -d ' ')
if [ "$BYTES" -lt 100000000 ]; then
  echo "存檔只有 ${BYTES} bytes，不合理，中止。" >&2
  rm -f "$OUT"
  exit 1
fi
(cd dist && sha256 "$(basename "$OUT")" > "$(basename "$OUT").sha256")
ls -lh "$OUT"
echo "完成：${TAG} → ${OUT}"
