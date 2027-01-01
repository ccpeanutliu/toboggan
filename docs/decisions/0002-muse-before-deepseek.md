# 0002 · M5 改為 Muse Glimmer 1.5，保留 DeepSeek 研究

2027-01-01 · owner 已確認模型優先順序。[執行計畫](../M5-MUSE.md)已核准。

## 背景

現有驗收環境為單張 A100 80 GB，可透過內部套件來源安裝依賴，沒有 Docker 或外網。DeepSeek [完整分片](../devlog/2026-12-30-m5a-deepseek-preflight.md)約 510 GB。Muse [官方 BF16 索引](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/model.safetensors.index.json)約 59.55 GB。這提供了單張卡驗證的機會，也能檢查現有排程與快取是否適用於局部及全域注意力交錯的模型。兩者的檔案大小均不能當作執行顯存。

## 決策

只取代 [0001](0001-models-and-performance.md) 第一項的第二模型選擇。Qwen3.8-27B 維持第一模型。M5 使用 `meta-models/Muse-Glimmer-1.5-30B`，先規劃 BF16 純文字。DeepSeek 後移，[研究交接](../ROADMAP.md#deepseek-從哪裡接回)完整保留。Qwen4 暫緩。

## 影響與未決事項

先累積可重跑的數值與 API 證據。保留 vLLM 為對照及回退方案，維持三類流量分開驗收和正式效能至少追平的要求。目標機權重、可用 vLLM 版本及測量結果仍待確認。僅授權 M5 整案的分階段 PR 與獨立審查後合併，不含修改依賴、部署或放寬既有驗收。
