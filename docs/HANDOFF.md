# M3.5-E2a 核對 GDN 與 KV 池的實際預留

基準 `1112b1a5dea550cbccfe27beb7d27136af4a6519`，分支 `feat/2026-12-21-m35e2a-r2`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

空閒的 slot 仍有實體張量。tools.cache_memory.pool_bytes 直接讀取各池張量大小，把已指派的整個 KV block 與 GDN slot 分開列出。混合精度案例每個 slot 有 28 bytes，三個 slot 已預留 84 bytes，即使兩個仍空閒。這只計張量內容，不含配置器、快照或暫存空間。

[指定測試與重跑指令](devlog/2026-12-21-m35e2a-r2.md)的結果為 `10 passed in 3.32s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2b，比較 GDN slot 數對 KV 容量的影響。
