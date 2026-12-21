# M3.5-D1 讓健康檢查反映連續推論失敗

基準 `539b4e3c5f3e9fe726bf12ca9f36c8d7fb803862`，分支 `feat/2026-12-21-m35d1`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

推論發生例外時，engine 會結束受影響的批次，但工作執行緒仍可存活。修正前連續三批失敗後仍回報健康。現在每個非空批次只計一次，連續三批失敗時 /health 回 503。三批是本輪採用的初始門檻，讓單次錯誤仍可恢復。閒置與取消不會清除失敗紀錄。服務仍接受請求，下一個成功的推論步驟會恢復健康，即使該請求尚未結束。若上游完全停止送入流量，仍需外部試探請求或重啟才能確認恢復。

[指定測試與重跑指令](devlog/2026-12-21-m35d1.md)的結果為 `37 passed in 6.56s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-D2，檢查同步 tokenizer 是否阻塞事件迴圈。正式流量下的健康門檻與恢復策略尚未驗證。
