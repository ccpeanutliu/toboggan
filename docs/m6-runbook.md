# M6 離線實驗與回退

先依 [Muse 單卡指南](muse-runbook.md)驗證未開優化的模型、金鑰與串流。以下皆是實驗選項。正式 27B、30B 和 vLLM 同卡對照尚未完成。

## 同一份文件被問兩遍

只在同一個信任範圍內的測試服務使用。後端只有一把金鑰時，許多前端使用者可能共用它。服務無法靠這把金鑰辨認租戶，命中時間也可能透露前文曾出現。不同租戶用獨立服務或關閉共享。不要相信請求自行填寫的範圍。

保留原命令的模型、認證和監聽設定，使用預設 profile，附加以下參數。

```bash
--enable-prefix-caching --prefix-interval 256 --prefix-entries 4
```

自動分段讀取，間距須符合模型與 KV 區塊的對齊要求，不能大於每步預算。每個保存點會保留全域頁和一份額外狀態。先預留足夠顯存，從小容量開始。若服務原本指定關閉分段，先移除該選項。

以相同模型、參數和完整編號重送同一筆至少 257 token 的請求。第一筆讀到 256 時保存，第二筆可直接接著讀最後一個。若剛好 256 個，仍要計算最後一段取得預測。重啟服務會清空暫存。比較輸出編號及停止原因，另用不同前文和容量壓力檢查淘汰。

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
