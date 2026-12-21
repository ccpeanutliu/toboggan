# M3.5-E2b 比較 GDN slot 數對 KV 容量的影響

基準 `1f18f476ea2243803018c04619adf28158939ce9`，分支 `feat/2026-12-21-m35e2b`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

相同的 cache 預算下，多保留 GDN slot 可能讓 KV 少掉一整個 block。tools.cache_capacity.capacity_rows 用整數計算可用的完整 block，也回報連一個 block 都放不下時的差額。預算需先扣除權重與其他保留量。這是容量試算，未更改伺服器政策。

[指定測試與重跑指令](devlog/2026-12-21-m35e2b.md)的結果為 `17 passed in 1.11s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2c，重播連續與分散 KV 分頁的單步解碼。
