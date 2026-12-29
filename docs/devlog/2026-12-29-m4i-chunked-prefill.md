# M4-I　切分長輸入與搶占恢復

## 做了什麼

[排程器](../../engine/core/scheduler.py)與[引擎](../../engine/core/engine.py)支援 `--enable-chunked-prefill`。開啟後 `--max-num-batched-tokens` 限制每步讀入量。整條輸入仍預留 KV 和狀態格，一次只切一條長請求，讓既有解碼穿插進來。這不會減少整條請求所需的 KV 容量，也不會讓後到的短題跳過佇列。預設沿用原有軟性併批預算。

## 為什麼這樣做

沿用現有 HF 參考實作的 KV 位置、卷積尾端、GDN 遞迴狀態。中間段只推進位置，不取樣、不通知串流。搶占後依相同邊界重讀 prompt，再逐步還原先前的輸出，避免把解碼合進讀入而改變 BF16 結果。取消或錯誤走原有釋放流程。

## 量測與發現

在 RTX 4070 SUPER、0.8B BF16、逐請求投影、HF 卷積和共用雙圖上，每題與單跑 64 步逐 token 比較。每段 64、128 各 18/18，分別有 232、213 步排程，147、168 步使用圖。另讓一個短請求剛拿到第一個 token 時插入 662 個 token 的長題，交錯計時各四次，量短請求拿到第二個 token 的引擎等待。這只衡量一次排程干擾，不代表總吞吐。

| 每段上限 | 整段中位數 | 切分中位數 |
| ---: | ---: | ---: |
| 64 | 157.2 ms | 113.6 ms |
| 128 | 157.4 ms | 119.9 ms |

曾把 7 個 8 號 token 切成 4＋3，第三個生成 ID 從 220 變成 333。在單筆無圖且無搶占也能重現。現在 BF16 和 FP16 要求按參考 GDN 的 64-token 邊界切分，尾段可較短。這是避免已知差異的限制，未證明所有可能輸入等價。16 頁壓力測試回到 8/8，另測兩題各 65 個 token、34 頁，確實搶占並重建跨段狀態，兩題都與單跑相符。

## 怎麼驗證的

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ruff check --no-cache .
ruff format --no-cache --check .
git diff --check
# Mac
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
# WSL
python -B -m pytest -p no:cacheprovider -q -m gpu --tb=short -rs
python -B -m tools.graph_startup > work/gate.json
for size in 64 128; do
  python -B -m tools.chunked_prefill --gate work/gate.json --size "$size"
done
```

實測沿用 M4-H 同權重、同機器的 gate.json。Mac 預設 710 passed、1 skipped（缺 M0 fixture）、22 deselected。WSL GPU 22 passed。Ruff、格式和差異檢查通過。新增測試涵蓋 1-token 尾段、取消、例外、重用狀態、逐層 KV 和 GDN、搶占及中間段不推進取樣亂數。

## 還沒做與下一步

下一步整合選用的服務加速路徑，驗證 GDN 與分段注意力。不同題目或硬體仍可能因低精度運算形狀產生差異。正式 27B、A100/H100 與 vLLM 未驗證。
