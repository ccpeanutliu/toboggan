# M6 離線實驗與回退

先依 [Muse 單卡指南](muse-runbook.md)驗證未開優化的模型、金鑰與串流。以下皆是實驗選項。正式 27B、30B 和 vLLM 同卡對照尚未完成。

## 同一份文件被問兩遍

只在同一個信任範圍內的測試服務使用。後端只有一把金鑰時，許多前端使用者可能共用它。服務無法靠這把金鑰辨認租戶，命中時間也可能透露前文曾出現。不同租戶用獨立服務或關閉共享。不要相信請求自行填寫的範圍。

保留原命令的模型、認證和監聽設定，使用預設 profile，附加以下參數。

```bash
--enable-prefix-caching --prefix-interval 256 --prefix-entries 4
```

間距須符合模型與 KV 區塊的對齊要求，不能大於每步預算。每個保存點會保留全域頁和一份額外狀態。先預留足夠顯存，從小容量開始。建議省略分段旗標，由精度決定。FP32 拒絕明確關閉分段，低精度拒絕明確開啟分段，後者必須預留整筆前文的運算空間。

以相同模型、參數和完整編號重送同一筆至少 257 token 的請求。兩種模式的 256 意義不同。

- FP32 自動分段。第一筆讀到 256 時保存，第二筆可直接接著讀最後一個，即使最後一個改了也能重用。
- BF16 等低精度只存超過 256 的整筆輸入，保留原本整段讀取。相同 257 個可省下全部 257 個，取出最後的特徵後重新算分數和抽樣。只改最後一個就全重算。已觀察到 GPU 分段會改變答案，故目前不對同一份文件的不同問題共享部分前文。Qwen 開啟時使用逐請求投影。

剛好 256 個時兩種模式都重讀。重啟服務會清空暫存。比較輸出編號及停止原因，另用不同前文和容量壓力檢查淘汰。

查看每筆日誌的 `prefix_hit_tokens` 和 /metrics 的 `llm_engine:prefix_cache_` 系列。`vllm:prefix_cache_queries` 和 `vllm:prefix_cache_hits` 計 token，lookups 和 requests_hit 計查找次數與命中次數，搶占重試可能多查。state_bytes 僅計額外快照張量。保存和還原秒數為主機呼叫時間，不代表 GPU 完成時間。沒有足夠空間時可能先淘汰本來能命中的前文。

答案不同、無命中變慢或記憶體不足時，移除三個參數並重啟，或指定 `--no-enable-prefix-caching`，恢復先前的分段設定。請勿將原始請求、金鑰、模型或測量報告加入 Git。

## 比較相同流量

在 repo 根目錄執行。微型模型使用本機合成權重。每輪 8 筆，聊天與文件問答依指定時間到達，批次同時到達。每筆生成 8 token。報告保留每次等待時間與所有差異，退出碼非零要先看 differences。

```bash
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m tools.m6.replay --interval 64 --repeats 3 --output work/m6/replay.json
python -m tools.m6.replay --device cuda --interval 64 --repeats 3 --output work/m6/cuda.json
```

off 是整段讀取，cold 從空快取開始，warm 先跑一筆。isolated 每次用新的信任範圍，因此無命中。pressure_off 和 pressure 限縮容量。先確認 outputs_match，才比較同模型同一流量的 ranges。每組 P95 樣本很少，適合抓退步，不能當作正式服務保證。每步同步的 CUDA 數字包含等候 GPU 的時間。請獨占測試裝置重測效能。

## 檢查 Qwen 內附草稿

先看[草稿盤點](m6-drafts.md)。以下使用本機 Qwen3.5-0.8B，mtp_check 為 CPU FP32。比較工具的 CUDA 模式要求原生 BF16。若使用 27B，須先檢查實體分片及可用顯存，不要直接在小記憶體的電腦上轉 FP32。

```bash
export MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
python -m tools.m6.draft_probe --model-dir "$MODEL_DIR"
python -m tools.m6.mtp_check --model-dir "$MODEL_DIR" --output work/m6/check.json
python -m tools.m6.mtp_bench --model-dir "$MODEL_DIR" --device cuda --max-tokens 8 --warmup 1 --repeats 3 --output work/m6/serial.json
python -m tools.m6.mtp_bench --model-dir "$MODEL_DIR" --device cuda --max-tokens 8 --warmup 1 --repeats 3 --packed --output work/m6/packed.json
```

同一檔案內的長度 0 是關閉對照。每次只跑一題，只選最高分。先查 passed 和 failures，再看 accepted_fraction、replayed、target_calls、latency_ms 及 speedup_vs_off。包含前文、草稿、驗證與重播，未含模型載入。整批驗證會換計算形狀，必須逐編號核對。任一差異都不採用該速度。HTTP 沿用一般解碼，未開放推測設定。Muse 助手待獨立驗證。

## 驗收快取開關與混批

固定每筆 64 個輸出、忽略 EOS，獨立單跑關閉快取，接著對照開啟快取的正序、反序及長短混合。每個並行度都先預熱一筆，再用不同信任範圍探測隔離。請使用同一組權重與輸入比較。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
python -m tools.m6.accept --model tiny-muse --output work/m6/tiny-muse.json
python -m tools.m6.accept --model tiny-qwen --output work/m6/tiny-qwen.json
```

以上是 CPU 版本。可加 `--device cuda` 跑原生 BF16。若有已核對的 M5-B 微型 Muse golden，可加 `--model-dir work/muse-golden`，省略時使用長度相同的合成輸入。兩者有不同 case_set_sha256，不可跨版本逐題比較。報告中 reuse 記錄使用部分前綴或完整提示。

### A100 上的正式模型

先依 [M5 指南](muse-runbook.md)完成關閉優化的驗證。停止占用同一張卡的推論服務，沿用指南中的 MODEL。Qwen 需另備 27B 本機目錄並先通過原驗證，設好 QWEN_DIR 才執行第二行。兩條獨立執行。

```bash
python -m tools.m6.accept --model muse --device cuda --model-dir "${MODEL:?}" --output work/m6/muse-30b.json
python -m tools.m6.accept --model qwen --device cuda --model-dir "${QWEN_DIR:?}" --output work/m6/qwen-27b.json
```

正式模型與 A100 尚未實測。先確認退出碼為零，JSON 中 complete、passed 皆為 true。進入 sweeps 的 2、4、8，forward 和 reverse 的 same 都要 18，long 要 4。每組 warm_hit、scope_isolated、idle_after_clear 都要為 true。peak_decode_batch 需達並行度與題數的較小者，每題 joint_decode_steps 大於零。first_diff 是第一個不同位置，從 0 開始。任何失敗都維持原路徑。即使全部通過，仍需 M0、正式逐層與同卡 vLLM 對照才能判斷可否替換。
