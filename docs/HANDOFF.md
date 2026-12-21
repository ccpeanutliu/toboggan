# M3.5-E2c 重播連續與分散 KV 分頁的單步解碼

基準 `9ca3e0c9172bef47005f8472629588d3d944a360`，分支 `feat/2026-12-21-m35e2c`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

跨頁時若只看輸出形狀，無法檢查邏輯順序。tools.cache_gather.decode_case 用可預期的 K 和 V 內容重播單步 decode，涵蓋整頁、跨頁與實體 block 不連續的情況。長度包含本次要寫入的 token，測試也核對例外後是否歸還資源。這是合成資料，未載入模型。

[指定測試與重跑指令](devlog/2026-12-21-m35e2c.md)的結果為 `23 passed in 1.13s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2d，分開量測索引建構與 KV gather。
