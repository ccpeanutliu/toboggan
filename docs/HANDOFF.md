# M5 · Muse Glimmer 1.5 30B

2027-01-01，分支 `feat/m5-muse-i`，基準 main `bad767e`。[M5-Muse-I](devlog/2027-01-01-m5-muse-i.md) 已整合，重跑指令與實測數據見日誌。Mac 的讀本、原始報告及模型素材均不提交。工作目錄以遠端 main 合併結果為準。

engine/frontend/muse.py 驗證純文字訊息、工具參數及對應結果。engine/server/muse_parser.py 按官方模板的收件人逐段解析，只有給使用者和公開說明的內容能進入正文。辨識工具呼叫但不執行。

J 要把模板和解析器接上 HTTP 服務，驗證串流、錯誤回覆和中斷後清理。

依[核准計畫](M5-MUSE.md)執行，每個 PR 由未參與實作的 subagent 獨立審查後才可合併。正式 30B、A100、vLLM 仍待實測。[DeepSeek 研究](ROADMAP.md)保留。

## 既有 Qwen 單卡驗證

A100 環境檢查由操作者回報通過。接下來在目標機執行 `.venv/bin/python -m tools.verify_a100 --model-dir /models/Qwen3.8-27B`，替換成實際路徑。先讀 [硬體說明](hardware.md) 與 [開發日誌](devlog/2026-12-31-verify-a100.md)。查看 `work/verify-a100/report.json` 的首個失敗階段，修正後用原指令續跑。

實測限微型模型與控制流程。27B BF16、FP32、vLLM 和完整 M0 缺口報告仍待驗證。讀本留在 Mac 忽略區。

## 上一階段 M4-K

本次整合分支 `feat/m4-k-bench`，基準 `488f3a8da902b3ae13be9b59c69d183b733782a4`。接手先確認遠端 main 與工作目錄。較早階段的量測與範圍見[里程碑](status.md#m4-效能)及[開發日誌](devlog/README.md)。

[M4-K](devlog/2026-12-30-m4k-paired-http.md) 四輪共 112/112 筆合成 HTTP 請求成功。4070 SUPER、0.8B BF16 的 accelerated 對 local 吞吐中位數比為 Chatbot 2.60 倍、RAG 1.10 倍、Batch 1.33 倍。正式模型與 vLLM 對照尚未驗證。

完整驗收、執行指令與限制見上方日誌。Mac 主工作目錄的離線互動頁在 `work/explainer/stages/m4-k.html`，原始量測和頁面均留在 Git 忽略區。程式、測試與文件由本次 PR 整合，WSL 驗收使用獨立工作目錄。沒有透過 Git 傳送模型或私有量測資料。

正式 M4 仍待目標環境。先按 docs/m0-runbook.md 在 A100、H100 取得 27B 的 M0 與 vLLM 基準，再按 docs/hardware.md 選擇並驗證目標卡核心、重跑 M1/M2 和同條件 HTTP 對照。保留預設路徑。
