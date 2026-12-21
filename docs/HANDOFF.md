# M3.5-C2 分開記錄首次排程與首個 token 的完成時間

基準 `7b74bfc27ca0169e8986dd05c1a2ec03c8fc75a0`，分支 `feat/2026-12-21-m35c2`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

原先在整個 step 結束後才記下首次排程，單 token 請求的等待時間會包含首次 forward。現在以 scheduler 選出批次後、forward 前的單調時鐘作為首次排程時間。後續 decode 或搶占後重排不覆寫首次時間。首個 token 與結束時間仍在 step 後記錄。伺服器的 inference 是首次排程至結束的經過時間，可能包含其間的等待。客戶端的 TTFT 另行量測。

[指定測試與重跑指令](devlog/2026-12-21-m35c2.md)的結果為 `38 passed in 6.69s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-D，先複核連續推論失敗後的 readiness。合法請求共用 RNG 的語意仍待評估。
