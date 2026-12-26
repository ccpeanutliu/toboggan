# 狀態

最後更新：2026-12-26

先讀[現行目標](CONTEXT.md)和[本輪交接](HANDOFF.md)。[第一輪架構審查](audit/AUDIT.md)已有 Windows CPU [驗證紀錄](devlog/2026-12-17-architecture-audit.md)。Mac CPU 複核與三方審查已彙整於 [M3.5 計畫](audit/2026-12-20-m35a.md)。正式替換門檻為同條件下至少追平 vLLM。Qwen4 暫緩，原有工件保留為歷史紀錄。

| Milestone | 狀態 | 說明 |
| --- | --- | --- |
| M0 基準與缺口實測 | 腳本完成，等 GPU 執行 | 見下方 |
| M1 Qwen3.8-27B 單一 sequence 的正確 forward | 進行中（替身模型已通過） | 替身模型 Qwen3.5-0.8B 在 CPU 上 fp32 與 bf16 各 20/20 通過；27B 與 GPU 上的驗收還沒做 |
| M2 Engine loop 與雙 cache | 進行中（Mac 上的驗收已通過） | 邏輯與不變性在 CPU 上驗證完；GPU 上的驗收未驗證 |
| M3 OpenAI-compatible server | 進行中（Mac 上的實作與測試完成） | 驗收的兩項（fixture 比對、gateway 整合測試）要等 GPU 環境的 fixture 與 owner 的回答 |
| M3.5 驗收可信度與架構修正 | 本機開發與回歸已完成 | [A～E 收尾核對](#m35-本機開發收尾) 與 [E2l 實測](devlog/2026-12-26-m35e2l.md) |
| M4 效能 | 未開始 | |
| M5 DeepSeek-V4.1-Flash-1214 | 未開始 | 先驗純文字路徑、量化與記憶體需求，待更新 M0 清單 |
| M6 Prefix caching 與 MTP | 未開始 | |
| M7 Prod hardening | 未開始 | |
| M8 選配與演練 | 未開始 | |

## M1

依 owner 在 2026-12-09 的決定，M1 先用替身模型 Qwen3.5-0.8B（同架構、小維度）在 Mac 的 CPU 上開發與驗證。

| 驗收項目（計畫 M1） | 狀態 |
| --- | --- |
| Weight loader（safetensors）、tokenizer、chat template | 完成。loader 對 tiny 與 0.8B 的 checkpoint 測過；frontend 送出的 token id 和 golden 在 20 個 prompt 上相同（tiny tokenizer） |
| Reference kernel：attention、GDN 單步與 chunk、RMSNorm、partial RoPE、gated attention 的 gate | 完成，`engine/kernels/reference/`，對 HF 原始函式的測試在 `tests/unit/test_kernels.py` |
| `tools/layerdiff` | 完成 |
| tiny-config 在 fp32 下誤差 < 1e-5 | 通過，`tests/tiny/test_engine.py` |
| 真實權重逐層誤差達標、greedy 256 token 與 HF 一致 | 替身模型 Qwen3.5-0.8B（CPU）：bf16 20/20，誤差全是 0（和 HF 逐位元相同）；fp32 20/20，逐層最大 1.77e-5（門檻依實測訂為 5e-5，依據見 M1 開發日誌）；greedy 全部一致。Qwen3.8-27B：未驗證（需要 GPU） |
| A100 與 H100 都通過 | 未驗證 |

## M2

| 驗收項目（計畫 M2） | 狀態 |
| --- | --- |
| Sequence、Scheduler（prefill 與 decode 分批）、Sampler、engine loop | 完成，`engine/core/` |
| CacheManager：paged KV pool、state slot pool、snapshot_state 與 restore_state | 完成，`engine/cache/manager.py` |
| Admission control：空間不足時 sequence 留在 waiting，不能 OOM | 完成；pool 小到會搶占的情況也測過 |
| 混合長度的 N 條 sequence 一起跑，greedy 輸出與逐條單獨跑相同 | tiny-config 通過（`tests/tiny/test_engine_loop.py`，含搶占）。替身模型 Qwen3.5-0.8B 真實權重 fp32 與 bf16 各 18 個 prompt、64 個 token 都相同（`tools/m2_invariance.py`）。GPU 上：未驗證 |
| 跑完 1 萬個 request 後兩個 pool 回到初始狀態 | tiny-config 通過（含搶占、abort、各種結束原因） |

## M3

| 驗收項目（計畫 M3） | 狀態 |
| --- | --- |
| `/v1/chat/completions`（串流與非串流）、`/v1/completions`、`/v1/models`、`/health`、`/metrics` | 完成，`engine/server/` |
| reasoning 與 tool parser 對齊 vLLM 的 `qwen3` 與 `qwen3_coder` | 完成。行為從 vLLM v0.35.0 原始碼查證；串流的切法有一處簡化（open-questions） |
| `chat_template_kwargs`：enable_thinking、reasoning_effort、preserve_thinking | 完成 |
| 不支援的欄位回 400 並指出欄位；`tool_choice` 只支援 auto 與 none | 完成 |
| sampling 預設值從 `generation_config.json` 讀 | 完成（照 vLLM，不分 thinking 模式；計畫的表要 owner 決定，見 open-questions） |
| CLI 是 vLLM flag 的子集，不支援的在啟動時報錯 | 完成 |
| metrics 用 `vllm:` 前綴；503、斷線取消、每個 request 一行 log、readiness | 完成。斷線後 cache 回到 idle 用真的 socket 測過 |
| M0 的 fixture 通過 schema 比對 | harness 完成（`tests/conformance/`），等 fixture |
| gateway 整合測試通過 | 未開始：要 owner 回答放在哪裡 |
| GPU 上 | 未驗證（KV cache 大小的計算、bf16、吞吐） |

## M3.5 本機開發收尾

依 [M3.5 審查整合](audit/2026-12-20-m35a.md) 的 A 至 E 逐項核對。下列本機開發與回歸已有證據，未列出其他必做的 E2 子項。本輪整合 E2h 至 E2l。正式環境驗收另依 M0 至 M4 追蹤。

| 範圍 | 核對結果 | 證據 |
| --- | --- | --- |
| A 驗收可信度 | 權重指紋、重跑隔離、HTTP 錯誤、CUDA 實算探測和失敗報告均有回歸測試 | [A1～A6 測試索引](audit/2026-12-20-m35a.md)、[日誌](devlog/2026-12-20-m35a.md) |
| B 串流與計時 | 驗證串流結尾與 usage，區分首個事件、可見文字和引擎首 token | [B](devlog/2026-12-20-m35b.md) |
| C 引擎 | 隔離失敗請求與後續取樣，分開排程和運算時間 | [C1](devlog/2026-12-20-m35c1.md)、[C2](devlog/2026-12-21-m35c2.md) |
| D 伺服器 | 連續失敗反映至 readiness，分詞移出事件迴圈，核對分段文字與推理計數 | [D1](devlog/2026-12-21-m35d1.md)、[D2](devlog/2026-12-21-m35d2.md)、[D3](devlog/2026-12-21-m35d3.md) |
| E1 排程 | 限制連續 prefill 造成的 decode 延後。單條超長 prefill 仍可獨自成批，切分留待 M4 | [E1](devlog/2026-12-21-m35e1.md)、[排程測試](../tests/unit/test_scheduler.py) |
| E2 記憶體與 cache | 核對 GDN slot 與 KV 預留，重播分頁解碼，拆開索引、gather、SDPA 與等待 | [E2a](devlog/2026-12-21-m35e2a-r2.md)、[b](devlog/2026-12-21-m35e2b.md)、[c](devlog/2026-12-21-m35e2c.md)、[d](devlog/2026-12-21-m35e2d.md)、[e](devlog/2026-12-21-m35e2e.md)、[f](devlog/2026-12-22-m35e2f.md) |
| E2 延遲與運算 | 從引擎、HTTP、prefill 和 decode 追至矩陣投影與 kernel 啟動。RTX 4070 SUPER 上用 0.8B 做了兩筆 HF 正確性抽測 | [E2g](devlog/2026-12-22-m35e2g.md)、[h](devlog/2026-12-26-m35e2h.md)、[i](devlog/2026-12-26-m35e2i.md)、[j](devlog/2026-12-26-m35e2j.md)、[k](devlog/2026-12-26-m35e2k.md)、[l](devlog/2026-12-26-m35e2l.md) |

**交給 M4 的建議順序**。先在可重現的基準下驗證融合 RMSNorm，再評估 GDN 遞迴與 CUDA graph。前兩項都要保留 PyTorch reference、檢查精度與狀態更新、重跑 M1/M2，並直接比較未啟用 profiler 的時間。切分 prefill 另需覆蓋 KV、GDN、取消及 recompute。這是候選順序，正式硬體與流量的結果可改變排序。

**仍缺的正式證據**。先依[現行模型決策](decisions/0001-models-and-performance.md)準備 Qwen3.8-27B 的 M0 設定。現有 A100/H100 範例仍含已暫緩的 Qwen4。再取得正式機 gap、golden、fixture 和 vLLM 基準，補 27B、gateway 及 Chatbot、RAG、Batch 的對照。正式替換門檻為同條件下至少追平 vLLM，見[現行目標](CONTEXT.md)。替身模型不代替正式驗收。

## M0


M0 的驗收是四樣東西：`docs/gap-report.md`、golden、`tests/conformance/fixtures/`、baseline 數字表。四樣都要在 GPU 環境執行後才會有。其中 golden 本體留在 GPU 環境內，帶回 repo 的只有它的摘要檔（`reports/golden-summary-*.json`）。目前的狀態：

| 驗收項目 | 腳本 | Mac 上的驗證 | GPU 上的結果 |
| --- | --- | --- | --- |
| 在 H100 用 vLLM 跑兩個模型，記錄吞吐量、TTFT、TPOT | `tools/bench`、`configs/m0.h100.example.toml` | 對假 server 跑通 | 未驗證 |
| 在 A100 用 vLLM 跑兩個模型，記錄能跑與失敗的組合 | `tools/accept`、`configs/m0.a100.example.toml` | 啟動成功、啟動失敗、逾時、port 被佔用、執行中被終止，五種情況都測過 | 未驗證 |
| 用 HF transformers 產生 golden，bf16 與 fp32 | `tools/golden` | tiny-config 的 Qwen3.8 與 Qwen4 架構，存下來的值和另一條獨立的 HF forward 一致 | 未驗證 |
| 錄下 vLLM 的 response 與 `/metrics` | `tools/record` | 對假 server 錄完全部案例 | 未驗證 |
| 打包、preflight、報告 | `tools/bundle.py`、`accept.sh` | 打包後解開，從 bundle 裡執行 `./accept.sh` 通過 | 未驗證 |
| 環境包與容器內執行 | `env/Dockerfile`、`env/build.sh`、`run-in-env.sh` | 在 Docker Desktop 上對真的 Docker 跑過：linux/amd64 與 linux/arm64 的 image 都建得起來，容器裡的驗收能啟動旁邊的 server 容器並收尾，各種中止方式都測過 | 未驗證（GPU、真的 Linux 主機、真的 vLLM image） |

### 驗收指令

Mac 上的測試：

```bash
make test
```

2026-12-10 加入 M3 之後的結果：`311 passed, 1 skipped`（M0 結束時 65 passed，M1 結束時 127 passed，M2 結束時 159 passed；skip 的是還沒有 fixture 的 conformance 測試）。

```bash
make lint
```

2026-12-10 的結果：`All checks passed!`、`121 files already formatted`。

GPU 環境的執行方式見 [m0-runbook.md](m0-runbook.md)。

2026-12-20 M3.5-A 的 Mac CPU 結果為 `414 passed, 1 skipped`。Ruff 檢查與格式通過。WSL2 的 RTX 4070 SUPER 已通過基本 CUDA 運算探測。詳見[驗證紀錄](devlog/2026-12-20-m35a.md)。

2026-12-20 M3.5-B 在 Mac CPU 完整執行得到 `491 passed, 1 skipped`。WSL2 的 benchmark、報告與驗收測試得到 `132 passed`。Ruff 檢查與格式通過。詳見[驗證紀錄](devlog/2026-12-20-m35b.md)。

### 下一步

M3.5 本機工作已收尾。依現行模型清單準備正式 M0 實測。

1. Owner 確認 [open-questions.md](open-questions.md) 裡關於 `/var/run/docker.sock`、NVIDIA container toolkit 與主機條件的問題。
2. 準備環境包（amd64 的版本已經在 2026-12-09 建好一份，放在 `dist/`，不在版本控制裡）與 vLLM 的 image。
3. Owner 照 runbook 在 A100 與 H100 各跑一趟，把 `reports/` 帶回來。第一趟建議先只跑 preflight 加一個啟動組合。
4. 依報告產生 gap report、放好 fixture，再決定 M1 的優先順序。
