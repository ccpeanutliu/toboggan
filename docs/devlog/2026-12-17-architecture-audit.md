# 2026-12-17 · 隔離工作目錄與第一輪架構審查

## 範圍與理由

基準為 `648ee5565fa4120219daad38cd78435f97867b90`。從獨立 repo 建出 Codex、Claude、Gemini 三個 linked worktree，各用自己的 branch、index、角色任務和忽略的本機交接檔。共用 Git objects、refs 與 repo 設定。沒有合併 WSL 未發佈的修改。這份紀錄只包含 Codex 自行驗證的結果。

先建立[決策摘要](../audit/CONTEXT.md)，以免接手者把歷史 Qwen4 或正式替換門檻 90% 當作現行需求。保留原計畫供追查。以 CPU 模擬工作負載分離控制流程和模型速度。[報告](../audit/AUDIT.md) 列出 file、行號、上游版本、建議測試及優先級。未改 engine、服務、測試或依賴。

## 發現與驗證

在 repo 根目錄，使用 Python 3.12.16、torch 2.15.0+cpu、httpx 0.29.0、pytest 9.2.0、ruff 0.17.6。Windows 獨立依賴目錄，設定 OMP_NUM_THREADS 和 MKL_NUM_THREADS 各為 1。重現腳本的斷言針對基準現象，修正後要改成新契約的回歸測試。

```sh
python -B docs/audit/repro.py
python -B -m pytest -p no:cacheprovider -q tests/unit/test_scheduler.py tests/unit/test_cache_manager.py tests/unit/test_bench.py tests/unit/test_sampler.py --tb=short
ruff check --no-cache .
ruff format --check --no-cache .
git diff --check
```

- [原始輸出](../audit/evidence.txt) 記錄兩組批次失敗後各留下 1 筆，64 次短請求期間既有回答無進展，17 token 一次跨過預算 4，單 token 的 inference 時間為 0，缺 DONE 仍成功，模擬 GPU 選填與必填有不同結果。延遲值會隨機器波動。
- 選定測試 34 passed。Ruff 檢查和格式通過。Git 已追蹤檔的 whitespace 檢查通過。其餘 pytest、真實 GPU、真實模型、API gateway、跨機效能、長時間穩定性均未驗證。

## 下一步

先校正量測、補 Batch 與排程回歸，再做 M0 正式環境資料收集及模型接入可行性。參見[未決問題](../open-questions.md)。本輪不改 milestone 完成狀態。
