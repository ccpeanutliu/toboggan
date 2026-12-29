# M4-H　CUDA Graph 冷啟動與回本點

[PR #17](https://github.com/ccpeanutliu/toboggan/pull/17) 已整合 M3.5-E2h～E2l。基準 `ab76e912b7cf29515fc7aa0dd9162d9dfc80ff47`，分支 `feat/2026-12-27-m4-rmsnorm`。此批整合 M4-A～H 和 AGENTS.md 規則。換機先比對 HEAD、分支和檔案。未經 owner 同意勿 commit、push。本機互動頁與資料只放在 Git 忽略區。

[M4-A](devlog/2026-12-27-m4a-rmsnorm.md) 的 Triton RMSNorm 仍為選用。[M4-B](devlog/2026-12-27-m4b-batch-drift.md) 定位 GPU 混批分歧。[M4-C](devlog/2026-12-27-m4c-request-local.md) 引入逐請求計算及 HF 分組卷積。[M4-D](devlog/2026-12-27-m4d-decode-graphs.md) 在此基礎上重播固定形狀的 GDN 解碼層。重跑時在原 M2 指令加上 `--request-local --hf-conv --decode-graphs 2 8`，完整指令與限制見日誌。預設引擎和服務尚未啟用。

[M4-E](devlog/2026-12-27-m4e-dynamic-graphs.md) 在 WSL RTX 4070 SUPER、Qwen3.5-0.8B BF16 上按合成時間送件。本機 HTTP 串流的突發組總時間減少 48.3%，分散組減少 15.1%。引擎另加兩筆取消時分別減少 49.3% 和 15.7%。動態長測 18 題 × 64 步全部與單跑相符。逐請求模式發生搶占後，現在先讀原題再逐步重建已輸出的片段，16 頁壓力組由 7/8 回到 8/8。大量搶占下可能增加恢復成本。

[M4-F](devlog/2026-12-27-m4f-graph-budget.md) 已於 2026-12-29 在 RTX 4070 SUPER 上實測，使用 0.8B BF16 和合成抵達時間。五種配置各 18/18，HTTP 共 60 輪、1,080 筆通過。共用雙圖的額外常駐顯存由 186.56 降到 31.29 MiB。相對不重播，突發複測與分散組的總耗時分別減少 47.2% 和 14.6%。

[M4-G](devlog/2026-12-29-m4g-graph-sweep.md) 在 RTX 4070 SUPER、0.8B BF16 測三種送件間隔與三種輸出長度。三種策略各 18/18，81 輪 HTTP 共 1,458 筆全部相符。共用雙圖相較不重播在八格省時 15.5%～69.4%，450 ms、4 個片段時未觸發重播。相較原雙圖，額外常駐顯存減少 83.2%，速度沒有一致的優勢。

[M4-H](devlog/2026-12-29-m4h-graph-startup.md) 在同一台 4070 SUPER 以 0.8B BF16 複驗，兩種策略各 18/18，計時共 1,218 筆 HTTP 請求全部相符。新程序首次建兩種圖合計中位數 624 ms，首批 18 筆各輸出 4 個 token，含程序啟動從 8.484 秒降至 7.361 秒。模型就緒時每批 2 或 8 筆、各輸出 4 或 12 個 token 的累計中位數均在首批領先。每筆僅 2 個 token 時，延長複測的 2 筆組在第 6～30 筆回本，8 筆組在第 16～24 筆回本。單筆不建圖。

本輪新增 `tools/graph_startup.py` 與 `tests/unit/test_graph_startup.py`，在 `tools/dynamic_graphs.py` 補記第一段非空文字。Mac 和 WSL 的程式、測試與實測結果已核對。兩端保留 `work/2026-12-29-m4h/` 中的 GPU 紀錄與 `changes.sha256`，該清單記錄整合前的版本。離線互動頁在 Mac 主工作目錄 `work/explainer/stages/m4-h.html`，頁面與原始資料均留在 Git 忽略區。

Mac 預設套件 701 passed、1 skipped（缺 M0 fixture）、21 deselected。WSL 指定套件 48 passed，整合前另執行 `python -B -m pytest -p no:cacheprovider -q -m gpu --tb=short -rs`，21 passed、702 deselected。兩端 Ruff 通過。WSL 啟用同一份離線環境後，在新的輸出目錄 `$D` 以 `python -B -m tools.graph_startup > "$D/gate.json"` 產生 64 步對照，再加 `--reference "$D/gate.json"` 分別跑 `--fresh`、無其他選項、`--one-step` 三組。詳見日誌。

這些回本點限定合成流量、固定批次、sm89 BF16、同一串流與固定權重。引擎與服務預設不變。下一步建議切分長輸入，先驗 KV 和 GDN 狀態及搶占後恢復，再評估延遲。加速核心與服務整合、固定工作負載對照及正式 27B、M0、A100/H100 和 vLLM 驗收見[剩餘工作](status.md#m4-h-後的工作盤點)。
