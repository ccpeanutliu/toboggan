# 第一輪審查時的背景

這份快照記錄當時的角色與限制。日後換機請從[現行目標](../CONTEXT.md)和[最新交接](../HANDOFF.md)開始。

2026-12-17 · 只適用於 [648ee5565fa4120219daad38cd78435f97867b90](https://github.com/ccpeanutliu/toboggan/tree/648ee5565fa4120219daad38cd78435f97867b90) 的第一輪唯讀架構審查。

## 當時的審查流程

1. 確認目前分支、HEAD、工作目錄與本角色指派相同，先讀 `AGENTS.md`、`docs/status.md`、`docs/devlog/README.md` 及其首篇 `2026-12-09-m3-openai-server.md`。再讀 `docs/PLAN.md`、`docs/open-questions.md` 和本輪任務。
2. 以下 owner 決策優先於 12 月 8 日計畫的舊目標。其他開發規則繼續適用。若執行結果與文件相異，保留兩份證據並註明版本，勿補造結果。
3. 同一個 worktree 同一時間只交給一個寫入者。Git 的 object store、refs 和設定仍共用，不要改共享設定或其他 checkout。禁止自行 commit、push、merge、reset、clean、切分支、下載權重或啟動訓練／GPU 工作。此輪回傳結論，由協調者整理報告。

## Owner 已確認的決策

| 主題 | 目前決策 | 舊文件的注意事項 |
| --- | --- | --- |
| 目的 | 企業 production 可維護、可回退優先，正式部署效能至少追平 vLLM | PLAN §1、§6 的 70% 可保留作原型參考，90% 不能當成正式放行門檻 |
| 模型 | 先 Qwen3.8-27B，開發替身 Qwen3.5-0.8B。第二個模型 DeepSeek-V4.1-Flash-1214，先做純文字。Qwen4 暫緩 | 不沿用舊 M5 的 Qwen4 權重、tokenizer、TP=2 或效能推估。保留過去研究和測試 |
| 參考實作 | HF／模型官方參考驗數值，vLLM 對照服務契約與效能，另研究 SGLang | 實作需核對授權、來源版本、官方 config。SGLang 尚非新增放行門檻 |
| 工作負載 | Chatbot、RAG、Batch 分開比較。TTFT、TPOT 越低越好，吞吐越高越好 | 服務延遲 SLO、請求分布、完成批次期限尚未確認 |
| 平台 | Mac M4 CPU 與 WSL2 本機 CUDA 做開發。正式目標為 A100、H100、H200 | 先評估單機。正式驗收用離線包與帶回的報告，實際拓撲依報告記錄 |

## 目前證據與缺口

- M0 工具已備。正式機 gap report、模型 golden、vLLM fixtures 與可比較 baseline 仍欠缺。M1 可對 0.8B 做 reference，沿用 owner 例外。M2/M3 有 CPU 實作，不等於已完成正式驗收。
- WSL 上的 BF16 矩陣運算、Docker CUDA 和當時本機修改後的測試結果只代表其當時工作目錄。未確認已進入這個 SHA 的 WSL 變更不可算入審查。執行過的合成 Agent 派工不代表已跑過模型。
- Gateway 位置與執行授權尚未確定。M0 的取得方式、正式 GPU 資源時段、模型 revision、vLLM／SGLang 映像 digest 均須隨報告記錄。

## 回報格式

每項寫下優先級、可定位的 file:line 或函式、能觸發的工作負載、影響、最小重現、建議修正與應失敗的回歸測試。標示為「已重現」「靜態推論」或「待量測」。若未發現問題，回報查過的路徑及殘餘風險。只交接可公開的內容。新 SHA、需求或角色要另立任務，舊結論不自動延用。
