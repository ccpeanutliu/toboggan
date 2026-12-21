# M3.5-E1 限制連續 prefill 對 decode 的延遲

基準 `a90f18f567a5b8295c3e3156f6fd3d2bb0b756e2`，分支 `feat/2026-12-21-m35e1`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

原本每一步都先接納 prefill，連續 64 個短請求能讓已開始的長對話停在第一個 token。保留分批執行，已有可執行的 decode 時最多讓一批 prefill 先行，再給 decode 機會。這是排程步數的限制，不保證固定毫秒數，也不消除資源不足造成的搶占。未切分 prefill 時，max_num_batched_tokens 限制的是合併請求的大小，單筆 17 token 輸入仍可單獨超過 4 token 的預算，不能當成顯存硬上限。

[指定測試與重跑指令](devlog/2026-12-21-m35e1.md)的結果為 `30 passed in 4.45s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E2，量測 GDN 記憶體預留與 KV gather。切分 prefill 留待 M4，一起驗證 logits、KV、GDN、取消和 recompute。
