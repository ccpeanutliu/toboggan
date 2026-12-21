# M3.5-E2d 分開量測索引建構與 KV gather

基準 `7fd9b9504f1fde4ca79d777eba330bae33d05182`，分支 `feat/2026-12-21-m35e2d`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

建立 view 會製作整段索引，append_kv 則同時寫入與取回 KV。tools.cache_timing.measure_decode 分別記錄兩段時間，並以相同索引額外重播一次唯讀 gather。重播與 append 的工作重疊，時間不能相加。逐次核對內容，暖身樣本不列入中位數。回傳張量的大小不代表尖峰用量或記憶體流量。

[指定測試與重跑指令](devlog/2026-12-21-m35e2d.md)的結果為 `14 passed in 1.19s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2e，輸出可重跑的 CPU cache 診斷報告。
