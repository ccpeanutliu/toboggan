# M3.5-D2 避免輸入分詞阻塞 HTTP 事件迴圈

基準 `1e724912cb04f3d51190a791ae13bcc26159054e`，分支 `feat/2026-12-21-m35d2`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

在 HTTP 事件迴圈直接執行聊天模板或文字編碼時，模擬分詞暫停會讓同一迴圈的 /health 一起等待。現在將兩種輸入處理移至背景執行緒，同一個輸入 tokenizer 的工作依序執行。取消等待中的請求不應讓尚在執行的分詞與下一個工作重疊。已提供 token ID 的請求可以略過分詞。這次驗收涵蓋事件迴圈的回應能力，未量測正式模型的吞吐。

[指定測試與重跑指令](devlog/2026-12-21-m35d2.md)的結果為 `52 passed in 6.74s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-D3，檢查分段訊息與 reasoning、stop 的計數。另以正式負載驗證輸入分詞吞吐與排隊情況。
