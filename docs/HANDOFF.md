# M3.5-C1 隔離同步批次驗證失敗對後續取樣的影響

基準 `ef10a49a911f4a3cdf0b8ea0cd0e5a11278d218e`，分支 `feat/2026-12-20-m35c1`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

同步 `generate` 原本在逐筆檢查輸入時就把請求加入 scheduler。一旦後面的輸入不合法，先前的請求會留到下一批，改變共用亂數的消耗順序。現在先完成整批配對、驗證與個別亂數產生器初始化，再依序入列。這樣可以保留原本已經在等待或執行的工作，也不必回復整個 scheduler。合法批次仍沿用原本的取樣規則。

[指定測試與重跑指令](devlog/2026-12-20-m35c1.md)的結果為 `18 passed in 5.04s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

下一步回到 M3.5-C 的單 token 排隊時間，分開記錄等待與 forward。另行評估有效請求共用 RNG 的語意。
