# M4 硬體與效能驗收

| 硬體 | 模型與用途 | 現況 |
| --- | --- | --- |
| RTX 4070 SUPER 12 GiB，sm89 | Qwen3.5-0.8B BF16，單卡 WSL2 | 已驗證選用設定的逐層抽測、混批和合成 HTTP 請求，數字見下表 |
| A100，sm80 | Qwen3.8-27B BF16 | 未驗證。待 M0、M1/M2 與兩套服務的原始報告 |
| H100，sm90 | Qwen3.8-27B BF16 | 未驗證。沒有對應 M0 基準，無法計算原型吞吐比 |

## 單張 A100 跑 Qwen3.8-27B BF16

在 Linux repo 根目錄使用已裝好套件的 Python 環境。只需讓一張 A100 對 PyTorch 可見，建議使用空閒的 80 GB 卡。請把路徑換成包含 config.json、tokenizer.json、分片和索引的本機模型目錄。

```bash
.venv/bin/python -m tools.verify_a100 --model-dir /models/Qwen3.8-27B
```

不需要 Docker、網路或手寫 TOML。請保持模型唯讀。預設寫入 `work/verify-a100/`，用 `--work-dir` 改至容量足夠、模型目錄以外的磁碟。單份完整 BF16 Golden 初估約 9 GB，另留單題、日誌及報告空間。環境或權重改變會用新子目錄。建議在 tmux 內跑，模型載入與重讀分片需要時間。

1. 核對 GPU、依賴、原生 BF16，再檢查架構、分片與檔案摘要。沒有外部校驗清單時，摘要只用來辨識本次輸入。
2. 用 Hugging Face 為 Hello 產生單題參考結果，再讓 Toboggan 比對。通過才進入完整 20 題 Golden 與逐層比對。沿用 layerdiff 的容忍值和同分判定。
3. 固定排除兩題長文，其他 18 題分別單跑和混批。兩邊都要產生 64 個片段，且每個編號相同。

看 `work/verify-a100/report.json` 最外層的 `status`。只有 `pass` 且退出碼 0 算通過。遇錯退出 1，未執行階段保留 pending。Ctrl+C 退出 130。重跑同一指令可續跑，環境與權重仍會重新檢查。要強制重算加 `--no-resume`。每輪更新總報告，需要保留歷史時先另存。詳細結果及日誌見各階段的 `output` 和 `log`，可能含本機路徑與測試文字。顯存峰值是各子程序的 PyTorch 配置和保留量，單位為位元組，非全卡用量。

這個流程只驗證單卡數值，不含 FP32、vLLM 服務對照、相容性或效能。更多限制見[開發日誌](devlog/2026-12-31-verify-a100.md)。

## 先檢查 CUDA 環境

在 repo 根目錄使用已裝好依賴的 Python 3.12 環境。需要 `uv`、`nvidia-smi` 和 GPU 套件，無需 Docker、權重或連外網。

```bash
.venv/bin/python -m tools.check_gpu
```

使用其他虛擬環境時，啟用後改用 `python -m tools.check_gpu`。指令不安裝或同步套件。它以相同的 Python 跑離線 `uv pip check`，列出實際套件版本（含 Triton 與 nvJitLink）、驅動清單、CUDA 架構、可用與總顯存（GiB）。每張 PyTorch 可見的卡都要通過加法與原生 BF16 矩陣乘法。需要限制卡數時沿用排程器分配的 `CUDA_VISIBLE_DEVICES`。

最外層 `status` 為 `pass` 且退出碼為 0 才算通過。失敗時退出碼為 1，依序查看 `dependencies`、`packages`、`cuda`、`bf16`。CUDA 失敗時 BF16 顯示 `skip`。回報錯誤時留意隱去本機路徑。套件相依性通過不能證明與鎖定檔完全一致。這項檢查不評估模型能否放入顯存，通過後仍要另跑 [M0](m0-runbook.md)。

## 開發機的對照

同一台機器依序跑 Toboggan 的 local 和 accelerated，兩者都開啟每步 128 token 的分段讀入。用戶端在本機走 HTTP 串流。下表是四輪各自的每秒輸出 token 數，左為 local、右為 accelerated。單位相同，越大越好。每輪每種設定、每個情境先暖身一筆。暖身是單筆，並不保證所有解碼圖都已建立。

| 合成情境 | 第 1 輪 | 第 2 輪 | 第 3 輪 | 第 4 輪 |
| --- | --- | --- | --- | --- |
| chatbot | 20.83 → 53.11 | 20.70 → 54.21 | 20.67 → 56.09 | 20.26 → 53.47 |
| rag | 11.62 → 12.48 | 10.45 → 12.46 | 11.30 → 12.80 | 11.32 → 12.13 |
| batch | 22.89 → 29.64 | 12.18 → 33.98 | 22.92 → 30.62 | 22.55 → 29.94 |

[M4-K 開發日誌](devlog/2026-12-30-m4k-paired-http.md) 列出每輪延遲與完整重跑方式。輸入是隨機 token，含多筆同時請求，沒有檢索、網路跨機、聊天模板或真實使用者到達時間。這裡量服務吞吐，正確性另見 [M4-J](devlog/2026-12-29-m4j-serving-kernels.md)。這兩組都沒有跑 vLLM，sm89 的選用設定不支援目標卡。

## 正式對照流程（未驗證）

1. 依 [M0 手冊](m0-runbook.md) 在目標卡取得 27B 的缺口報告、HF golden、相容性 fixture 與 vLLM 基準。保留完整的離線程式包版本、GPU 型號與容量、驅動、模型與 tokenizer revision、精度、張量並行度、啟動參數和計時原始檔。
2. 先跑下列 reference 檢查。目標卡新增任何加速核心後，都要再用與服務相同的核心和排程做逐層、greedy、混批、搶占及相容性驗證，記錄略過的題目。未通過時不要拿效能數字作替換決策。
3. 使用相同硬體輪流啟動兩個端點，避免共用 GPU 的干擾。對齊服務名、權重、context 容量、並行、快取、解碼參數和最大批次等設定。固定客戶端版本，對調順序複測，不混用跨版本報表。每個 suite 兩邊都要跑完。舊 M0 報告缺少請求摘要時，保留原報告並用同一版 client 重測。

```bash
# CONFIG 指向目標機的 M0 設定檔
python -m tools.layerdiff --config "$CONFIG" --model qwen3_8_27b --dtype bf16 --device cuda
python -m tools.m2_invariance --config "$CONFIG" --model qwen3_8_27b --dtype bf16 --device cuda --max-tokens 64

# 下列使用 Bash。GPU 為型號及容量，REV 為同一份不可變模型版本。
# VLLM_BUILD、TOBOGGAN_BUILD 分別填入伺服器的映像摘要或程式碼版本。
mkdir -p work
measure_service() {
  python -m tools.bench --suite "$SUITE" --model Qwen/Qwen3.8-27B --base-url "$1" \
    --meta gpu="$GPU" --meta revision="$REV" --meta dtype=bf16 --meta tp=1 \
    --meta engine="$2" --meta build="$3" --out "work/$SUITE-$2.json"
}
SUITE=service
# 只啟動 vLLM，等候健康檢查通過
measure_service "$VLLM_URL" vllm "$VLLM_BUILD"
# 停止前一個服務，再啟動 Toboggan 並確認就緒
measure_service "$TOBOGGAN_URL" toboggan "$TOBOGGAN_BUILD"
python -m tools.bench.compare --suite "$SUITE" "work/$SUITE-vllm.json" \
  "work/$SUITE-toboggan.json" > "work/$SUITE-pair.json"
```

`service` 是工程對照用的合成長度，尚無正式流量分布。Chatbot 是 512 入、128 出，並發 1 和 8。RAG 是 8192 入、256 出，並發 1 和 8。Batch 是 512 入、2048 出，並發 32 和 64。另以 `SUITE=plan` 重跑原計畫的 rollout、8K 與 100K 三組。端點不支援的長度、失敗或缺樣都要記為缺口，禁止刪除該列後比對。確認 token 範圍與模型詞表相容，調整時兩端同步使用 `--vocab-max`。

工具會核對報告內的條件，實際設備、啟動參數與版本仍要對照原始紀錄。倍率為 Toboggan 除以 vLLM。吞吐越高越好，首個 choice、第一段非空文字、後續每 token 與總延遲越低越好。逐組保留成功率、P50 與 P99。70% 僅為原型參考，正式替換要求[同條件至少追平 vLLM](decisions/0001-models-and-performance.md)，仍需通過正確性、相容性與穩定性驗收。
