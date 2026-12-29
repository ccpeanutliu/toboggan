# M4-J　把分段注意力、GDN 與解碼圖接到服務

## 做了什麼

服務讀取 `TOBOGGAN_PROFILE`。預設 default 維持既有載入方式。local 用逐請求投影、正規化與 HF 卷積，graphs 加上共用暫存的 2、8 人解碼圖，accelerated 再用 Triton RMSNorm、合併 GDN 求解和分段注意力。後三者限制 sm89 BF16 及替身尺寸。自動估算 KV 空間時按 M4-F 常駐數字多留 32 MiB，手動指定 block 時由操作者控管。保留原有 CUDA 預留額。

## 為什麼這樣做

分段後新的一段要讀取舊快取。PyTorch 2.15 的 lower-right causal bias 可表達這個偏移，由 SDPA 挑選可用實作，讓支援的後端免去展開重複的鍵值與大遮罩。無偏移、單步或形狀不合時走 reference。沒有鎖定特定 FlashAttention 後端。GDN 的兩次三角求解共用係數，將右側並排後只呼叫一次。兩項都保留 reference 與等價測試。

## 過程中發現的事

4070 SUPER、Qwen3.5-0.8B 尺寸、BF16，暖身後交錯量測，每個版本 6 輪、每輪 40 次，表內為單次耗時的中位數（μs）。注意力另有 512 個快取 token。

| 新 token | 注意力原版 → 選用 | 注意力相對誤差 | GDN 原版 → 選用 |
| --- | --- | --- | --- |
| 64 | 220.73 → 96.35 | 0.00257 | 1492.34 → 1480.27 |
| 128 | 221.74 → 96.22 | 0.00245 | 1846.68 → 1837.40 |
| 512 | 242.57 → 97.90 | 0.00270 | 3877.57 → 3823.22 |

GDN 的輸出與狀態相對誤差均為零，時間差僅約 0.5%～1.4%，可能受雜訊影響。注意力誤差低於 0.01。六個短題未涵蓋所有分段偏移，另用長題及搶占測試。128 預算下既有請求等下一步的中位數，開啟分段前後為 149.5 與 108.0 ms，各四次。

## 怎麼驗證的

沿用 M4-A 與 M4-C 的 HF golden 目錄，以及 M4-H 的 gate.json。變數 GOLDEN_A、GOLDEN_C、GATE、MODEL_DIR 指向本機資料。指令從 repo 根目錄執行。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
ruff check .
ruff format --check .
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
# 下列在 WSL GPU 執行
python -B -m pytest -p no:cacheprovider -m gpu -q -rs --tb=short
python -B -m tools.prefill_bench
mkdir -p work
common=(--config configs/proxy.qwen3_5_0_8b.toml --model qwen3_5_0_8b --dtype bf16 --device cuda --profile accelerated)
python -B -m tools.layerdiff "${common[@]}" --golden "$GOLDEN_A" --prompts raw_short_en,chat_hello --out work/layer2.json
python -B -m tools.layerdiff "${common[@]}" --golden "$GOLDEN_C" --prompts raw_code,chat_system,chat_zh,chat_code --out work/layer.json
python -B -m tools.chunked_prefill --gate "$GATE" --size 128 --profile accelerated
# 服務與 client 分別在兩個終端機執行，PORT 為同一個可用埠
TOBOGGAN_PROFILE=accelerated python -B -m engine.server --model "$MODEL_DIR" --served-model-name proxy --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len 1104 --max-num-seqs 8 --num-gpu-blocks-override 552 --enable-chunked-prefill --max-num-batched-tokens 128 --generation-config vllm
python -B -m tools.bench --base-url "http://127.0.0.1:$PORT" --model proxy --prompt-mode token_ids --custom smoke:256:8:2:4 --out work/smoke.json
```

Mac 712 passed、1 skipped（缺正式 M0 fixture），GPU 24 passed，Ruff 通過。HF 2/2 加 4/4，逐層、逐位置和 logits 誤差為 0，greedy、frontend 一致。混批 18/18，213 步中 168 次重播。服務健康檢查通過，HTTP 4/4、25.0 tok/s。這組只驗證服務接通。

## 還沒做與下一步

接下來固定三種 HTTP 工作負載，按相同請求比較服務。目標機的加速核心選擇、27B M1/M2 與 vLLM 對照仍未驗證。
