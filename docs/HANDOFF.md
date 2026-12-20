# 目前交接 · M3.5-A 驗收工具

2026-12-20。基準為 `main` 的 `35318e2511c6499c102bca399bf5d2bf0bd40d76`，開發分支為 `feat/m35a-acceptance`。合併後從最新 `main` 接手。請先確認 `git status --short --branch`、`git rev-parse HEAD` 和 `git worktree list`。勿重設其他 checkout。

- Windows [第一輪審查](audit/AUDIT.md) 已在 Mac CPU 複核。三方觀察與後續順序見 [M3.5 計畫](audit/2026-12-20-m35a.md)。
- A1–A6 的實作、測試、[執行手冊](m0-runbook.md)與[開發日誌](devlog/2026-12-20-m35a.md)隨分支交付。工作區分工結果已整合，不需另套 patch。引擎和 bench client 未變更。
- Mac CPU 完整測試 `414 passed, 1 skipped`。WSL2 的 RTX 4070 SUPER 通過 CUDA 探測，隱藏 GPU 後必填失敗、選填略過。另有 75 項指定測試通過。缺少真實 M0 fixture，27B、gateway 與 vLLM 效能未驗證。
- 續跑前確認磁碟與 I/O 預算。權重依內容重算 SHA-256，舊指紋會失效。報告、封存檔與 golden 摘要用 run_id 關聯，失敗封存檔只供診斷。

在已安裝鎖定依賴的 Python 3.12 環境執行以下檢查。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --check --no-cache .
```

下一步從 `tests/unit/test_bench.py` 開始 M3.5-B。先讓遺失 DONE、尾段錯誤與零 token 的案例重現，再改 `tools/bench/client.py`。保留合法的空文字與多 token chunk 測試。分開討論首個事件、可見文字和實際 token 的量測，避免把資料不足的值當作效能證據。
