# M3.5-E2g 分離引擎整段延遲與取樣、SDPA 的 profiler 重播

基準 `b0478b272f04a96324e421003adc2929308eb138`，分支 `feat/2026-12-22-m35e2g`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

新增 python -m tools.engine_profile --model-dir MODEL_DIR，在本機 checkpoint 上以固定輸入比較 greedy 與固定種子取樣。先量測引擎從 token 輸入至產出整段 token 的時間，再以相同輸出做獨立 profiler 重播。主機事件含等待與巢狀時間，不能直接當成 GPU kernel 時間。這條路徑不含 HTTP、分詞、模型載入，不代表正式工作負載。

[指定測試與重跑指令](devlog/2026-12-22-m35e2g.md)的結果為 `14 passed in 6.20s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

比較 HTTP 與引擎的時間界線，補正式工作負載的同步、取樣和 GPU 對照。
