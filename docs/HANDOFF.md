# A100 驗證前的環境檢查

分支 `feat/a100-check`，基準 main `885b2fa`。本次只包含離線工具、測試和文件，未變更依賴與現有驗收流程。另一工作目錄的 M5-A 不在此分支。

[開發日誌](devlog/2026-12-31-gpu-check.md) 記錄本機結果與限制。下一步在目標機執行 `.venv/bin/python -m tools.check_gpu`。確認四項通過並記下實際版本，再用 Qwen3.8-27B BF16 驗證單題與完整 Golden。WSL 的 4070 SUPER 已通過環境檢查，A100 與模型均待驗證。

## 上一階段 M4-K

本次整合分支 `feat/m4-k-bench`，基準 `488f3a8da902b3ae13be9b59c69d183b733782a4`。接手先確認遠端 main 與工作目錄。較早階段的量測與範圍見[里程碑](status.md#m4-效能)及[開發日誌](devlog/README.md)。

[M4-K](devlog/2026-12-30-m4k-paired-http.md) 四輪共 112/112 筆合成 HTTP 請求成功。4070 SUPER、0.8B BF16 的 accelerated 對 local 吞吐中位數比為 Chatbot 2.60 倍、RAG 1.10 倍、Batch 1.33 倍。正式模型與 vLLM 對照尚未驗證。

完整驗收、執行指令與限制見上方日誌。Mac 主工作目錄的離線互動頁在 `work/explainer/stages/m4-k.html`，原始量測和頁面均留在 Git 忽略區。程式、測試與文件由本次 PR 整合，WSL 驗收使用獨立工作目錄。沒有透過 Git 傳送模型或私有量測資料。

正式 M4 仍待目標環境。先按 docs/m0-runbook.md 在 A100、H100 取得 27B 的 M0 與 vLLM 基準，再按 docs/hardware.md 選擇並驗證目標卡核心、重跑 M1/M2 和同條件 HTTP 對照。保留預設路徑。
