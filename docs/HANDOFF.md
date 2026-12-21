# M3.5-E2e 輸出可重跑的 CPU cache 診斷報告

基準 `135f767ed1be778e4b503877ebb60c202023cdf5`，分支 `feat/2026-12-21-m35e2e`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

用 python -m tools.cache_profile --contexts 16 128 512 --block-size 16 --warmup 2 --repeats 7 可重跑 CPU 合成測試，輸出包含環境、池大小、容量試算及兩種分頁的計時中位數。長度含最後一個 token。回歸測試另以長度 1 和 9 核對輸出。容量試算不會改變實際配置。尚未比較 SDPA、真實工作負載、GPU 或端到端效能，不能依此判定最大瓶頸。

[指定測試與重跑指令](devlog/2026-12-21-m35e2e.md)的結果為 `16 passed in 1.13s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2 的實機 profiler 與端到端對照，分開驗證 SDPA、取樣與同步，再決定優化順序。切分 prefill 留待 M4。
