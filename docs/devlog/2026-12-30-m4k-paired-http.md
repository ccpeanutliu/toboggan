# M4-K　固定三組 HTTP 請求，逐項比較吞吐與延遲

## 做了什麼

[bench](../../tools/bench/__main__.py) 增加三組可重播的請求規格。plan 沿用原始 M0 長度與並發，service 依 Chatbot、RAG、Batch 分組，proxy 讓小卡能在一分鐘內跑完單次短測。原本沒有指定 suite 的預設工作量不變。具體規格與正式機流程見[硬體紀錄](../hardware.md)。

[compare](../../tools/bench/compare.py) 讀取兩份 schema 2 報告。比對 GPU、TP、精度、模型與版本、取樣與計時選項、每一組長度、並發、筆數與請求摘要。要求兩邊有引擎和 build 記錄。逐筆檢查含暖身的 usage 長度，防止平均值相同卻有錯誤。出現失敗、缺樣、吞吐與總時間不合或無效延遲就拒絕換算。指定 suite 時，即使雙方都漏掉同一組也無法通過。

## 為什麼這樣做

每個端點各自啟動，同時跑兩套會競爭同一張卡。用相同的種子按序號產生 token ID，設定 ignore_eos 固定輸出長度。計時結束才重新產生計畫中的 JSON，按暖身與請求的送件序號逐筆更新 SHA-256，只存摘要。這能比對請求內容，並發時的實際抵達順序與隨機取樣文字仍可能不同。硬體與版本來自操作時填寫的資料，工具不能從 HTTP 反查。舊報表沒有逐筆長度檢查和摘要，需要重測。

## 過程中發現的事

RTX 4070 SUPER、WSL2、Qwen3.5-0.8B BF16、單卡。伺服器版本為 M4-J 的 `488f3a8`，用本次開發中的 benchmark 量測。兩邊都開分段，local 使用逐請求投影與 HF 卷積，accelerated 疊加共用雙圖、融合正規化與兩項讀入優化。每輪都重開服務，第一、三輪先跑 local，第二、四輪先跑 accelerated。各組先暖身一筆。單筆暖身不會先建好多人解碼圖，首批成本包含在計時內。

| 情境 | 輸入 | 輸出 | 同時請求上限 | 每輪每組筆數 |
| --- | ---: | ---: | ---: | ---: |
| chatbot | 128 | 16 | 2 | 4 |
| rag | 640 | 8 | 1 | 2 |
| batch | 64 | 8 | 8 | 8 |

表內為 local → accelerated。TTFT 從送出量到第一個 choice，另列第一段非空文字。TPOT 是後續每個輸出 token 的平均等待。P99 只描述這幾個樣本，無法估計正式服務的尾端延遲。

| 情境 | 輪次 | 輸出 tok/s | TTFT P50 ms | 首段文字 P50 ms | TPOT P50 ms | TTFT P99 ms | 整筆 P99 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chatbot | 1 | 20.83 → 53.11 | 111.62 → 110.64 | 111.62 → 110.64 | 94.91 → 32.76 | 149.32 → 149.72 | 1.54 → 0.69 |
| chatbot | 2 | 20.70 → 54.21 | 149.42 → 115.69 | 149.42 → 115.69 | 93.02 → 31.31 | 243.26 → 164.38 | 1.55 → 0.67 |
| chatbot | 3 | 20.67 → 56.09 | 115.48 → 106.65 | 115.48 → 106.65 | 95.41 → 30.88 | 153.44 → 140.29 | 1.56 → 0.64 |
| chatbot | 4 | 20.26 → 53.47 | 113.53 → 113.08 | 113.53 → 113.08 | 97.57 → 32.32 | 152.92 → 148.72 | 1.60 → 0.68 |
| rag | 1 | 11.62 → 12.48 | 355.79 → 341.99 | 355.79 → 341.99 | 47.42 → 42.59 | 357.42 → 343.15 | 0.69 → 0.64 |
| rag | 2 | 10.45 → 12.46 | 420.74 → 338.98 | 420.74 → 338.98 | 49.10 → 43.16 | 473.12 → 339.47 | 0.79 → 0.64 |
| rag | 3 | 11.30 → 12.80 | 368.99 → 333.42 | 368.99 → 333.42 | 48.30 → 41.57 | 369.56 → 337.00 | 0.71 → 0.63 |
| rag | 4 | 11.32 → 12.13 | 366.26 → 353.40 | 366.26 → 353.40 | 48.54 → 43.65 | 368.98 → 361.94 | 0.71 → 0.66 |
| batch | 1 | 22.89 → 29.64 | 467.83 → 448.62 | 467.83 → 448.62 | 306.92 → 221.67 | 1143.38 → 1042.61 | 2.79 → 2.15 |
| batch | 2 | 12.18 → 33.98 | 478.84 → 391.22 | 478.84 → 391.22 | 602.15 → 197.27 | 1204.58 → 857.53 | 5.24 → 1.88 |
| batch | 3 | 22.92 → 30.62 | 470.65 → 426.40 | 470.65 → 426.40 | 305.57 → 215.78 | 1134.26 → 993.31 | 2.79 → 2.08 |
| batch | 4 | 22.55 → 29.94 | 477.80 → 434.98 | 477.80 → 434.98 | 311.01 → 220.35 | 1155.10 → 1035.08 | 2.83 → 2.13 |

分別取四次吞吐中位數再相除。聊天 20.68 → 53.84（2.60 倍），RAG 11.31 → 12.47（1.10 倍），批次 22.72 → 30.28（1.33 倍）。聊天首段文字的四輪 P50 中位數僅從 114.50 降至 111.86 ms，後續 TPOT 則從 95.16 降至 31.81 ms。第一輪聊天 TTFT P99 多 0.40 ms。RAG 每次只有一筆，沒有多人解碼圖的收益。第二輪批次對照組異常慢，未找到確切原因，故加跑兩輪並保留原值。三個情境都無法單獨歸因到某一個核心，也不能外推到 27B。

## 怎麼驗證的

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ruff check --no-cache .
ruff format --no-cache --check .
git diff --check
# Mac
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
# WSL
python -B -m pytest -q -p no:cacheprovider tests/unit/test_bench*.py --tb=short
python -B -m pytest -p no:cacheprovider -m gpu -q --tb=short -rs

# 每次選 local 或 accelerated，將 PORT 設成可用埠。
# MODEL_DIR 指向已有的單一權重分片替身模型。兩個終端機共用上述變數。
TOBOGGAN_PROFILE="$PROFILE" python -B -m engine.server --model "$MODEL_DIR" \
  --served-model-name proxy --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
  --max-model-len 1104 --max-num-seqs 8 --num-gpu-blocks-override 552 \
  --enable-chunked-prefill --max-num-batched-tokens 128 --generation-config vllm
# 第二個終端機，I 設為輪次 1 到 4。每次送完就關閉對應服務。
D=work/m4-integration
mkdir -p "$D"
REV=$(sha256sum "$MODEL_DIR"/model*.safetensors | cut -d" " -f1)
URL="http://127.0.0.1:$PORT"
curl --noproxy '*' -sf "$URL/health"
python -B -m tools.bench --base-url "$URL" --model proxy --prompt-mode token_ids \
  --suite proxy --meta gpu=RTX4070SUPER --meta dtype=bf16 --meta tp=1 \
  --meta revision="$REV" --meta engine="toboggan-$PROFILE" --meta build="$(git rev-parse HEAD)" \
  --out "$D/$PROFILE-$I.json"
# 每輪兩份原始報告都備妥後
python -B -m tools.bench.compare --suite proxy "$D/local-$I.json" "$D/accelerated-$I.json" > "$D/checked-$I.json"
```

Mac 737 passed、1 skipped（缺 M0 fixture）。WSL benchmark 112 passed、GPU 24 passed。Ruff 與 diff 檢查通過。HTTP 正式計時 112/112，另有 24 次單筆暖身，四組配對驗證通過。這些請求使用合成的 token ID，沒有驗證答案內容。

## 還沒做與下一步

正式 M4 仍待目標環境。先按 docs/m0-runbook.md 在 A100、H100 取得 27B 的 M0 與 vLLM 基準，再按 docs/hardware.md 選擇並驗證目標卡核心、重跑 M1/M2 和同條件 HTTP 對照。保留預設路徑。
