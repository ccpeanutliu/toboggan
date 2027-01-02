# M7 · 大模型基礎設施

2027-01-03，分支 `feat/m7-o`，基準 main `9627e74`。依[核准計畫](M7.md)分階段執行。[M7 整合 日誌](devlog/2027-01-03-m7-o.md)記錄重跑指令、實測與限制。M7 本機實作與驗收收尾，微型混批 720/720，低精度未達篩選條件，服務維持單卡預設。正式環境先依 M5 指南驗證單卡 Muse，再取得 DeepSeek 48 個分片、釐清補齊編號 1 與 2 的差異、核對參考與多卡拓撲。後續開發另待核准。測試輸出、模型與互動讀本只留在本機。正式 27B、30B、M0 與 vLLM 同卡結果仍待驗證，沒有部署。

# M6 · 減少重複運算

2027-01-02，分支 `feat/m6-final`，基準 main `4fcb9d1`。依[核准計畫](M6.md)分階段執行。[M6 整合 日誌](devlog/2027-01-02-m6-final.md)記錄重跑指令、實測與限制。M6 本機開發收尾，兩模型微型驗收相符，低精度限整筆重用，MTP 限離線。後續依 A100 指南完成正式模型基準、M6 開關對照與同卡 vLLM 實測，維持原服務和回退條件。測試輸出、模型與互動讀本只留在本機。正式 27B、30B、M0 與 vLLM 同卡結果仍待驗證，沒有部署。

# M5 · Muse Glimmer 1.5 30B

## 在 A100 上接手

2027-01-02，分支 `docs/muse-a100-runbook`，基準 main `28288c3`。從[單卡操作指南](muse-runbook.md)依序執行。Mac 已用微型模型核對 HTTP 指令，89 項測試通過，重跑方式見[日誌](devlog/2027-01-02-muse-runbook.md)。本次只改文件，讀本與測試輸出留在 Mac。下一步是正式 30B 單卡驗收，通過後才啟動 API 並驗證金鑰。

## 共用服務補充

2027-01-01，分支 `feat/server-bearer-auth`，基準 main `a2ee4cb`。服務改為預設只聽本機，設定 `TOBOGGAN_API_KEY` 後除健康探測外都需 Bearer 驗證。使用方式見[服務操作說明](server-auth.md)。本機 62 項針對性測試通過，範圍及重跑指令見[開發日誌](devlog/2027-01-01-server-api-key.md)。讀本與量測留在 Mac，沒有部署。下一步是在已分配的 A100 上做正式模型驗收，再測跨機代理和串流。

## 模型驗證

2027-01-01，分支 `docs/m5-muse-h-cuda`，基準 main `8e55274`。A–L 本機程式、測試與文件已合併。WSL2 連線恢復後，在獨立目錄核對離線包並完成 [H 的 GPU 補測](devlog/2027-01-01-m5-muse-h.md)。RTX 4070 SUPER 上微型 BF16 單跑與 Hugging Face 相符 20/20。並行 2、4、8 筆時，正反序各 18/18、長短交錯各 4/4，與同卡單跑一致。重跑指令見 H。原始量測、模型素材與互動讀本不提交。

[M5-Muse-L](devlog/2027-01-01-m5-muse-l.md) 的比較工具先核對 K，再用同一張卡輪流啟動 Toboggan 和 vLLM，分別比較 Chatbot、RAG、Batch。下一步見[單卡操作說明](muse-runbook.md)。

正式 30B 需要 K 驗收與同卡成對重播，缺少可用 A100 及獲准的 vLLM 環境，不能確認可替換或切換流量。

依[核准計畫](M5-MUSE.md)執行，每個 PR 由未參與實作的 subagent 獨立審查後才可合併。正式 30B、A100、vLLM 仍待實測。[DeepSeek 研究](ROADMAP.md)保留。

## 既有 Qwen 單卡驗證

A100 環境檢查由操作者回報通過。接下來在目標機執行 `.venv/bin/python -m tools.verify_a100 --model-dir /models/Qwen3.8-27B`，替換成實際路徑。先讀 [硬體說明](hardware.md) 與 [開發日誌](devlog/2026-12-31-verify-a100.md)。查看 `work/verify-a100/report.json` 的首個失敗階段，修正後用原指令續跑。

實測限微型模型與控制流程。27B BF16、FP32、vLLM 和完整 M0 缺口報告仍待驗證。讀本留在 Mac 忽略區。

## 上一階段 M4-K

本次整合分支 `feat/m4-k-bench`，基準 `488f3a8da902b3ae13be9b59c69d183b733782a4`。接手先確認遠端 main 與工作目錄。較早階段的量測與範圍見[里程碑](status.md#m4-效能)及[開發日誌](devlog/README.md)。

[M4-K](devlog/2026-12-30-m4k-paired-http.md) 四輪共 112/112 筆合成 HTTP 請求成功。4070 SUPER、0.8B BF16 的 accelerated 對 local 吞吐中位數比為 Chatbot 2.60 倍、RAG 1.10 倍、Batch 1.33 倍。正式模型與 vLLM 對照尚未驗證。

完整驗收、執行指令與限制見上方日誌。Mac 主工作目錄的離線互動頁在 `work/explainer/stages/m4-k.html`，原始量測和頁面均留在 Git 忽略區。程式、測試與文件由本次 PR 整合，WSL 驗收使用獨立工作目錄。沒有透過 Git 傳送模型或私有量測資料。

正式 M4 仍待目標環境。先按 docs/m0-runbook.md 在 A100、H100 取得 27B 的 M0 與 vLLM 基準，再按 docs/hardware.md 選擇並驗證目標卡核心、重跑 M1/M2 和同條件 HTTP 對照。保留預設路徑。
