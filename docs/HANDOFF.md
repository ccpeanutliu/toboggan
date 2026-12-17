# 目前交接 · Mac 複核第一輪架構審查

2026-12-17 · Windows Codex → Mac Codex · **下一步只做 CPU 複核，先不改 engine。**

## 目前位置

- 共用分支為 `main`。審查時的程式基準是 [648ee5565fa4120219daad38cd78435f97867b90](https://github.com/ccpeanutliu/toboggan/tree/648ee5565fa4120219daad38cd78435f97867b90)。文件提交會讓 HEAD 往前移。先比對相關程式碼，不要為了對齊 SHA 退回舊版本。
- Windows 來源工作分支為 `audit/codex-648ee55`。交接所需的報告、重現程式和輸出都在這個 repo。沒有待套用的 engine 修改，不需另匯入先前的 ZIP 或 patch。WSL 原 checkout 的未提交變更不在審查基準內。
- Codex 在 Windows CPU 用模擬模型、HTTP 串流和 GPU 探測重現五項現象，選定測試 34 項通過。[審查報告](audit/AUDIT.md) · [原始輸出](audit/evidence.txt) · [環境與指令](devlog/2026-12-17-architecture-audit.md)。
- 尚未取得 Claude、Gemini 的獨立複核結果。Mac 複核、完整 pytest、正式模型與 GPU 效能仍待驗證。Mac 不依賴 Herdr、Windows 掛載或 GPU。

## 在 Mac 的第一個任務

先依 [AGENTS.md](../AGENTS.md) 確認目錄、現行目標與工作狀態。使用 repo 根目錄的既有 Python 3.12 環境。若有本機修改，保留它們並標明與基準的差異。檢查[腳本](audit/repro.py)後，執行以下指令。

```sh
git status --short --branch
git rev-parse HEAD
git diff --stat 648ee5565fa4120219daad38cd78435f97867b90 -- engine tools tests pyproject.toml uv.lock
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -B docs/audit/repro.py
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/unit/test_scheduler.py tests/unit/test_cache_manager.py tests/unit/test_bench.py tests/unit/test_sampler.py --tb=short
```

腳本斷言描述當時的異常。若中途失敗，查明原因並分開核對其餘案例。禁止把未執行項目當作通過。不同機器的模擬運算時間可以不同。

| 順序 | 待核對的觀察 | 起點 |
| --- | --- | --- |
| 1 | 有 usage 但缺少 DONE 仍成功。區分首個事件、可見文字與完整結尾，增查尾段錯誤 | [bench client](../tools/bench/client.py)、[accept](../tools/accept/pipeline.py) |
| 2 | 單 token 請求的模擬 forward 被算進排隊時間 | [AsyncEngine](../engine/server/async_engine.py)、[metrics](../engine/server/metrics.py) |
| 3 | GPU 選填時的 pass 無法證明 CUDA 可用 | [preflight](../tools/accept/preflight.py)、[對應測試](../tests/unit/test_accept.py) |
| 4 | 批次第二筆錯誤後，第一筆被下一次 generate 執行 | [LLMEngine](../engine/core/engine.py) |
| 5 | 連續 64 條短請求使既有對話停在 1 token。單條長 prompt 還能超過 prefill 預算 | [Scheduler](../engine/core/scheduler.py) |

逐項回報「已重現」「此版未重現」「僅靜態確認」或「受阻」，附實際版本、檔案與行號、指令、差異、最小回歸案例及建議的修復順序。先在對話交付複核結果，不自行提交修補。

## 下次換機

用新的工作摘要取代本頁的目前位置和第一個任務。記錄日期、交接方向、分支、基準 SHA、已同步及未同步的變更、實測指令與結果、尚未驗證項目、下一個可執行任務及其驗收方式。保留長期決策在 [CONTEXT.md](CONTEXT.md)，歷史細節移到[日誌](devlog/README.md)。
