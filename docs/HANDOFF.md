# M5 · Muse Glimmer 1.5 30B 規劃

2027-01-01，分支 `docs/m5-muse-roadmap`，基準 main `3075769`（已含 #22、#23）。owner 已核准[整份執行計畫](M5-MUSE.md)，含限期例外、階段內平行分工及每個 PR 獨立審查通過後合併。

以規劃 PR 0 起步，記錄一次授權與微型 reference 例外，再按 M5-Muse-A 到 L 分階段交付。先同步最新 main 並確認原 DeepSeek 五檔未變。每階段在 Mac 主目錄留讀本與驗證結果，禁止提交本機素材。未決工作和判定標準見 [Roadmap](ROADMAP.md)、[調查紀錄](devlog/2027-01-01-m5-muse-plan.md)及[未決問題](open-questions.md)。

歷史 DeepSeek M5-A 的程式、設定、清單、測試和日誌已從原工作目錄原樣保留。原工作目錄與 WSL 的研究副本未改動。下方是獨立的 Qwen 驗收工作，不需要等它完成才規劃 Muse。

## 既有 Qwen 單卡驗證

A100 環境檢查由操作者回報通過。接下來在目標機執行 `.venv/bin/python -m tools.verify_a100 --model-dir /models/Qwen3.8-27B`，替換成實際路徑。先讀 [硬體說明](hardware.md) 與 [開發日誌](devlog/2026-12-31-verify-a100.md)。查看 `work/verify-a100/report.json` 的首個失敗階段，修正後用原指令續跑。

實測限微型模型與控制流程。27B BF16、FP32、vLLM 和完整 M0 缺口報告仍待驗證。讀本留在 Mac 忽略區。

## 上一階段 M4-K

本次整合分支 `feat/m4-k-bench`，基準 `488f3a8da902b3ae13be9b59c69d183b733782a4`。接手先確認遠端 main 與工作目錄。較早階段的量測與範圍見[里程碑](status.md#m4-效能)及[開發日誌](devlog/README.md)。

[M4-K](devlog/2026-12-30-m4k-paired-http.md) 四輪共 112/112 筆合成 HTTP 請求成功。4070 SUPER、0.8B BF16 的 accelerated 對 local 吞吐中位數比為 Chatbot 2.60 倍、RAG 1.10 倍、Batch 1.33 倍。正式模型與 vLLM 對照尚未驗證。

完整驗收、執行指令與限制見上方日誌。Mac 主工作目錄的離線互動頁在 `work/explainer/stages/m4-k.html`，原始量測和頁面均留在 Git 忽略區。程式、測試與文件由本次 PR 整合，WSL 驗收使用獨立工作目錄。沒有透過 Git 傳送模型或私有量測資料。

正式 M4 仍待目標環境。先按 docs/m0-runbook.md 在 A100、H100 取得 27B 的 M0 與 vLLM 基準，再按 docs/hardware.md 選擇並驗證目標卡核心、重跑 M1/M2 和同條件 HTTP 對照。保留預設路徑。
