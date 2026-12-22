# M3.5-E2f 單步 cache 與 SDPA 診斷

基準 `67e2e27e9feb1d32ace1c08b3ab0889a50e23d86`，分支 `feat/m35e2f-decode-profile`。變更和重跑方式都隨分支提交，不需要額外 patch。接手時請先看 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的工作。

新增 `python -m tools.cache_decode_profile --device cpu --contexts 16 128 512`。以固定前綴重播單步 cache 和 SDPA，核對均勻注意力的解析結果。Mac CPU 的 Ruff 通過，指定測試 43 passed，全測 589 passed、1 skipped。完整指令、限制和長序列誤差見[開發日誌](devlog/2026-12-22-m35e2f.md)。

WSL 的 RTX 4070 SUPER 已通過 18 組合成 CUDA 案例，最長 65,536 tokens。接續 E2 的 profiler，分開檢視 device kernel、主機等待、取樣與端到端延遲。M0 正式 fixture、27B、資料中心 GPU 與 gateway 未驗證。切分 prefill 留待 M4。
