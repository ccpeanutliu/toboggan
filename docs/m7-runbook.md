# M7 離線實驗

所有命令在 repo 根目錄執行，使用專案釘選環境。若無法連網，事先準備好權重、依賴、程式和對照資料。這些指令只執行研究工具，沒有改動 HTTP 服務預設、模型原始檔或部署。

## 先分辨三種數字

1. 編碼容量是把指定矩陣壓縮後的位元組數，加上沒有改動的其他權重。尺度也占空間。
2. 載入峰值是執行中同時存在的資料。這裡先把低精度權重解回完整矩陣，每層會暫時同時擁有原始、編碼、解碼三份資料。
3. 解碼後的首字和吞吐只能比較相同計算精度的執行。要證明原生低精度加速還需要不同實作。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
mkdir -p work/m7
python -m tools.m7.capacity --model qwen --model-dir "$MODEL_DIR" --batch 4 --workspace-mib 2048
python -m tools.m7.quant_bench --model-dir "$MODEL_DIR" >work/m7/cpu.json
python -m tools.m7.quant_bench --model-dir "$MODEL_DIR" --device cuda >work/m7/cuda.json
```

CPU 用 FP32，CUDA 用原生 BF16。先用完整權重取得每個位置的分數，另兩次各重新載入，以一層一層的方式轉碼再展開。兩個方案都以相同輸入作答。每一類用給定文字的前半段自由生成，另用完整文字做逐位置比較。每題暖身一次、實測三次，另有一題 JSON 續寫可檢查第一行物件。沒有連到任何工具或 API。

先看 reports 中各類的 numerical_screen、generated_match 與 tool_example，再看時間。門檻見[M7 計畫](M7.md)。即使數值都過關，這四組短文字和一題 JSON 也不足以核准使用，release_qualified 固定為 false。若有任一項失敗，繼續使用原本的 BF16。

## 拆成多份還能答對嗎？

先依 [M5-B](devlog/2027-01-01-m5-muse-b.md) 準備微型 Muse 固定對照。下列工具只用 CPU FP32 和本機 Gloo，須允許程序間的回環連線。輸出放在對照資料夾之外。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
mkdir -p work/m7
python -m tools.m7.tp --output work/m7/tp.json
python -m tools.m7.tp_accept --muse-golden work/muse-golden --output work/m7/tp-accept.json
```

第一份報告檢查分數和短生成。第二份要同時確認 complete 與 passed。逐項核對兩個模型在 1、2、4 份與 2、4、8 路並行下，正反各 18 題、兩長兩短 4 題皆和原模型單跑完全一樣。每題 joint_decode_steps 須大於零，代表它實際和另一題一起產字。長短組只有 4 題，即使上限 8 也只會看到 4。

每個程序先讀完整微型權重再分片，並保留自己的輸入與輸出層。這無法證明載入時省下顯存。只有研究工具支援這種執行方式，HTTP 服務仍只接受 TP 1。若結果不合，先比原始輸入、第一個不同位置和各程序回報，勿把切分打開到服務。

## 專家、搬移與跨程序

不需要正式權重。先跑 CPU 測試和合成基準。啟用 Gloo 的測試會在本機開工作程序，請允許 loopback。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p work/m7
python -m pytest -q -rs --tb=short tests/unit/test_m7_*.py
python -m tools.m7.moe_bench --device cpu --output work/m7/moe.json
python -m tools.m7.offload >work/m7/host-cpu.json
```

在有原生 BF16 的 CUDA 環境另執行下列指令。第一條中跨專家派送需兩張卡與 NCCL，只有一張會跳過該項。指定 GPU 標記不會跑上面的 CPU 測試。

```bash
mkdir -p work/m7
python -m pytest -q -rs --tb=short -m gpu tests/unit/test_m7_*.py
python -m tools.m7.moe_bench --device cuda --output work/m7/moe-gpu.json
python -m tools.m7.offload --device cuda >work/m7/host-gpu.json
```

- 先核對 moe 報告的 passed、每一組 max_abs 和允許誤差，再看 median_ms。router 和 skew 都是 8 選 2 的小矩陣實驗。unused_rows 是為了湊齊長度多做的工作。模型原本 384 選 6 的路由另驗。
- 查表的 hits 要和 hot_rows、rows 一起看。bytes 只記未命中列搬往 GPU 的資料量，CPU 結果固定為零。peak_bytes 是這組放置方式目前為止的配置峰值。比較同一批索引，全部常駐時沒有鎖頁暫存的差別。
- 一張卡能檢查轉碼、分組和查表。核對真實權重前不要把這些實驗串接到服務。多卡測試通過也只證明該次合成交換，仍須驗證分片載入、整模數值、生成、故障清理和實際拓撲。

## 用容量先排除不可能的配置

準備 [M5-A 清單](../configs/m5.deepseek.sha256) 中 14 個非權重檔案，按[設定](../configs/m5.deepseek.toml)放在 work/m5a 下。保留原始相對路徑。試算不需要另外 48 個權重分片。缺檔或摘要不符要先核對資料來源，不要修改清單繞過檢查。

```bash
mkdir -p work/m7
python -m tools.deepseek_preflight --config configs/m5.deepseek.toml
python -m tools.m7.placement >work/m7/placement-8192-1.json
python -m tools.m7.placement --context 32768 --batch-size 8 >work/m7/placement-32768-8.json
python -m tools.m7.placement --context 1048576 >work/m7/placement-1048576-1.json
python -m tools.m7.placement --reserve-bytes 5000000000 >work/m7/placement-reserve.json
```

每張卡預設 80,000,000,000 位元組，可用 `--device-bytes` 改為實際值。先看最大分片至少多大，再扣掉每張卡預留。負數表示連理想均分都放不下。非負只代表仍需量測。若快取無法切分，改看 replicated_cache_remaining_upper_bound_bytes。host_engram 還要另備足夠的主機 RAM。請保留版本、裝置、輸入、原始 JSON 和峰值，供下一次對照。

若 48 個分片都到齊，先用 `python -m tools.deepseek_preflight --config configs/m5.deepseek.toml --verify-weights`，再查補齊編號差異、正式參考輸出與原生低精度算子。A100 單卡上的正式 Muse 驗證仍走 [M5 指南](muse-runbook.md)。M7 不需要調整 API key 或服務參數。
