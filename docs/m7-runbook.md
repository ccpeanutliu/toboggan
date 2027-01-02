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
