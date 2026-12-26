# M3.5-E2l 與本機開發收尾

基準 `3bc7d426192c26a2f877979882ecfe3bf5b416a7`，分支 `feat/2026-12-26-m35e2h`。本次整合 E2h 至 E2l 的單請求引擎、HTTP、prefill 與 decode 量測工具、測試及開發日誌。換機請先同步 main，確認包含本輪變更。原始量測檔留在各自的 worktree。

[本輪日誌](devlog/2026-12-26-m35e2l.md)包含重跑指令、實測和範圍限制。在 `tools/decode_host.py` 加入 `--kernel-detail`，擴充 `tests/unit/test_decode_host.py`，沒有更動正式推論引擎。原始資料在 Git 忽略的 `work/2026-12-26-m35e2l/`。

RTX 4070 SUPER、Qwen3.5-0.8B bf16、單請求 128 token 輸入。greedy 三步 decode 一般計時中位數 142.43 ms。每三步 6,030 次 CUDA kernel 啟動，兩處層內 RMSNorm 合計 1,440 次，GDN 遞迴 1,404 次。此處只量現況，尚無加速前後對照。

兩端 Ruff 檢查與格式通過，指定測試各 62 passed。Mac 與 WSL 完整測試各 639 passed、1 skipped。兩端均因缺少 M0 正式 fixture 而跳過 `tests/conformance/test_fixtures.py`。

[里程碑核對表](status.md#m35-本機開發收尾)整理 M3.5 的 A 至 E、驗收證據與未完成事項。本機診斷已收尾。接下來核對 Qwen3.8-27B 的 M0 設定與正式基準。M4 優先評估 RMSNorm 融合與 GDN 遞迴，需驗證數值等價及實際延遲。正式的 27B、gateway、三種負載與 vLLM 對照仍待驗收。
