# M3.5-E2g 分離引擎整段延遲與取樣、SDPA 的 profiler 重播

基準 `b0478b272f04a96324e421003adc2929308eb138`，分支 `feat/2026-12-22-m35e2g`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

新增 python -m tools.engine_profile --model-dir MODEL_DIR，在本機 checkpoint 上以固定輸入比較 greedy 與固定種子取樣。先量測引擎從 token 輸入至產出整段 token 的時間，再以相同輸出做獨立 profiler 重播。主機事件含等待與巢狀時間，不能直接當成 GPU kernel 時間。這條路徑不含 HTTP、分詞、模型載入，不代表正式工作負載。

[實測結果與重跑指令](devlog/2026-12-22-m35e2g.md)涵蓋 Mac CPU 的 Qwen3.5-0.8B 和 RTX 4070 SUPER 的 tiny，各跑兩種長度與兩種取樣模式。兩端指定測試各 15 passed，完整測試見 [PR #16](https://github.com/ccpeanutliu/toboggan/pull/16)。實機重播修正了時間單位讀取和取樣重複計數。尚缺 M0 正式 fixture，gateway、27B 與正式效能未驗證。

下一步以相同輸入核對 HTTP 與引擎量測，分開記錄分詞、排隊、首個 token 與整段請求。
