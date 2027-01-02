# 狀態

最後更新：2027-01-03

[M6 本機結果](M6.md) · [離線驗證與回退](m6-runbook.md)。快取預設關閉，低精度僅重用整筆相同提示，草稿解碼限離線比較。

[在 A100 80 GB 驗證 Muse 30B 並啟動 API](muse-runbook.md) 已整合環境準備、驗收續跑與服務金鑰檢查。[操作範例實測](devlog/2027-01-02-muse-runbook.md)限微型模型的本機回環連線。

[共用 HTTP 服務金鑰](devlog/2027-01-01-server-api-key.md) 支援 Bearer 標頭與串流。預設只監聽本機，跨機使用請先看[服務操作說明](server-auth.md)。公司代理與正式模型連線待驗證。

[現行 Roadmap](ROADMAP.md) · [M5-Muse-A 至 L 的工作與驗收條件](M5-MUSE.md)。已核准分階段實作及獨立審查後合併。

新增[單機 CUDA 環境檢查](devlog/2026-12-31-gpu-check.md)，在載入權重前核對套件和 BF16 運算。A100 80 GB 環境檢查由操作者回報通過。[單卡 BF16 驗證工具](devlog/2026-12-31-verify-a100.md)已串起單題、20 題逐層與 18 題混批比對。27B 實際結果待驗證。

先讀[現行目標](CONTEXT.md)和[本輪交接](HANDOFF.md)。[第一輪架構審查](audit/AUDIT.md)已有 Windows CPU [驗證紀錄](devlog/2026-12-17-architecture-audit.md)。Mac CPU 複核與三方審查已彙整於 [M3.5 計畫](audit/2026-12-20-m35a.md)。正式替換門檻為同條件下至少追平 vLLM。Qwen4 暫緩，原有工件保留為歷史紀錄。

| Milestone | 狀態 | 說明 |
| --- | --- | --- |
| M0 基準與缺口實測 | 腳本完成，等 GPU 執行 | 見下方 |
| M1 Qwen3.8-27B 單一 sequence 的正確 forward | 進行中（替身模型已通過） | 替身模型 Qwen3.5-0.8B 在 CPU 上 fp32 與 bf16 各 20/20 通過；WSL 的 0.8B BF16 選用逐請求計算及 HF 分組卷積後，GPU 抽測 6/6 通過。27B 與正式 GPU 驗收待補 |
| M2 Engine loop 與雙 cache | 進行中（Mac 上的驗收已通過） | CPU 驗證通過，WSL 的 0.8B BF16 預設混批 14/18，選用逐請求計算及解碼重播後 18/18，見 [M4-D](devlog/2026-12-27-m4d-decode-graphs.md) |
| M3 OpenAI-compatible server | 進行中（Mac 上的實作與測試完成） | 驗收的兩項（fixture 比對、gateway 整合測試）要等 GPU 環境的 fixture 與 owner 的回答 |
| M3.5 驗收可信度與架構修正 | 本機開發與回歸已完成 | [A～E 收尾核對](#m35-本機開發收尾) 與 [E2l 實測](devlog/2026-12-26-m35e2l.md) |
| M4 效能 | 本機開發與對照已完成，正式驗收未完成 | [M4-A 融合 RMSNorm 實測](devlog/2026-12-27-m4a-rmsnorm.md)、[M4-B 混批診斷](devlog/2026-12-27-m4b-batch-drift.md)、[M4-C 正確性與成本](devlog/2026-12-27-m4c-request-local.md)、[M4-D 解碼重播](devlog/2026-12-27-m4d-decode-graphs.md)、[M4-E 動態流量](devlog/2026-12-27-m4e-dynamic-graphs.md)、[M4-F 共用暫存](devlog/2026-12-27-m4f-graph-budget.md)、[M4-G 流量與長度](devlog/2026-12-29-m4g-graph-sweep.md)、[M4-H 冷啟動](devlog/2026-12-29-m4h-graph-startup.md)、[M4-I](devlog/2026-12-29-m4i-chunked-prefill.md)、[M4-J](devlog/2026-12-29-m4j-serving-kernels.md)、[M4-K](devlog/2026-12-30-m4k-paired-http.md) |
| M5 Muse Glimmer 1.5 30B | A–L 已合併，正式驗收待測 | [H 補測](devlog/2027-01-01-m5-muse-h.md) 4070 SUPER 微型 BF16 單跑 20/20，混批正反序各 18/18。[L](devlog/2027-01-01-m5-muse-l.md) 的 30B、A100 與 vLLM 對照待測 |
| M6 前綴快取與推測式解碼 | M6 整合 | [M6 本機開發收尾，兩模型微型驗收相符，低精度限整筆重用，MTP 限離線](devlog/2027-01-02-m6-final.md) · [計畫](M6.md) · 正式模型及 vLLM 待驗 |
| M7 量化、多卡、MoE | M7 I | [兩個微型模型在 CPU Gloo 上用 1、2、4 個程序完成 720 次混批對照，兩輪報告相同](devlog/2027-01-03-m7-i.md) · [計畫](M7.md) · 正式模型及 vLLM 待驗 |
| M8 DeepSeek-V4.1-Flash-1214 | 後移，編號暫定 | [原 M5-A](devlog/2026-12-30-m5a-deepseek-preflight.md) 純文字輸入 4/4，完整權重、推論與 GPU 未驗證 |
| 上線穩定性與回退 | 未完成 | 保留原 M7 要求，仍為服務替換前置條件 |
| 選配與接入演練 | 未開始 | 原 M8 工作繼續保留 |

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
| 混合長度的 N 條 sequence 一起跑，greedy 輸出與逐條單獨跑相同 | tiny-config 通過（`tests/tiny/test_engine_loop.py`，含搶占）。替身模型 Qwen3.5-0.8B 真實權重 fp32 與 bf16 在 Mac 各 18 個 prompt、64 個 token 都相同（`tools/m2_invariance.py`）。RTX 4070 SUPER 的 BF16 實測見 [M4-B](devlog/2026-12-27-m4b-batch-drift.md)，預設仍未通過。[M4-C](devlog/2026-12-27-m4c-request-local.md) 逐請求與 [M4-D](devlog/2026-12-27-m4d-decode-graphs.md) 解碼重播各 18/18 |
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

依 [M3.5 審查整合](audit/2026-12-20-m35a.md) 的 A 至 E 逐項核對。下列本機開發與回歸已有證據，未列出其他必做的 E2 子項。[PR #17](https://github.com/ccpeanutliu/toboggan/pull/17) 已整合 E2h 至 E2l。正式環境驗收另依 M0 至 M4 追蹤。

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

## M4 效能

[M4-A](devlog/2026-12-27-m4a-rmsnorm.md) 加入選用的 Triton RMSNorm，限定 sm89、二維連續 BF16、隱藏維度 1,024。在 RTX 4070 SUPER 上以 Qwen3.5-0.8B 做單請求測試，128 token 輸入與 4 token 輸出，greedy 三步解碼中位數從 144.828 降到 128.044 ms。這是替身模型的開發數據。兩筆 HF 比對通過，M2 較長的混批測試仍有分歧。

[M4-B](devlog/2026-12-27-m4b-batch-drift.md) 量到四題最早的投影差異均在第一層 mlp.gate_proj。原始單筆與混批 14/18 一致。保留排程和快取，只在讀入與解碼時逐請求計算線性投影和正規化，對照組 18/18 一致。尚未把這個做法用於服務，M2 預設混批仍未通過。

[M4-C](devlog/2026-12-27-m4c-request-local.md) 新增兩個獨立選項。按請求計算投影與正規化後 18/18，這一輪混批從 25.5 秒變為 48.3 秒。另以 HF 分組卷積消除 chat_code 的逐層超標。兩項一起啟用，M1 抽測 6/6、M2 混批 18/18。

[M4-D](devlog/2026-12-27-m4d-decode-graphs.md) 保留逐請求計算與 HF 分組卷積，對指定批次大小的 GDN 解碼層使用 CUDA Graph。RTX 4070 SUPER 上 18/18，192 步中有 189 步重播，混批計時含建圖共 17.6 秒。另在同一程序各跑一輪，M4-C 和 M4-D 全部 1,152 個輸出片段一致，耗時由 62.431 降至 17.797 秒。8 題同輸出交錯短測，暖身後每組四輪的中位數由 3.500 降至 1.380 秒。預設維持原狀。正式 M4 仍需 A100、H100 實機及 M0 基準。

[M4-E](devlog/2026-12-27-m4e-dynamic-graphs.md) 用合成到達時間送入實際請求。本機 HTTP 串流的突發組總時間減少 48.3%，分散組減少 15.1%。引擎另加兩筆取消時分別減少 49.3% 和 15.7%。動態 64 步維持 18/18，另修正逐請求模式搶占後重算的差異，壓力案例由 7/8 回到 8/8。正式流量仍未驗證。

[M4-F](devlog/2026-12-27-m4f-graph-budget.md) 12-29 完成 WSL GPU 驗收。五種配置各 18/18，HTTP 共 60 輪、1,080 筆通過。共用雙圖的額外常駐顯存由 186.56 降到 31.29 MiB。相對不重播，突發複測與分散組的總耗時分別減少 47.2% 和 14.6%。

[M4-G](devlog/2026-12-29-m4g-graph-sweep.md) 在 RTX 4070 SUPER、0.8B BF16 測三種送件間隔與三種輸出長度。三種策略各 18/18，81 輪 HTTP 共 1,458 筆全部相符。共用雙圖相較不重播在八格省時 15.5%～69.4%，450 ms、4 個片段時未觸發重播。相較原雙圖，額外常駐顯存減少 83.2%，速度沒有一致的優勢。

[M4-H](devlog/2026-12-29-m4h-graph-startup.md) 在同一台 4070 SUPER 以 0.8B BF16 複驗，兩種策略各 18/18，計時共 1,218 筆 HTTP 請求全部相符。新程序首次建兩種圖合計中位數 624 ms，首批 18 筆各輸出 4 個 token，含程序啟動從 8.484 秒降至 7.361 秒。模型就緒時每批 2 或 8 筆、各輸出 4 或 12 個 token 的累計中位數均在首批領先。每筆僅 2 個 token 時，延長複測的 2 筆組在第 6～30 筆回本，8 筆組在第 16～24 筆回本。單筆不建圖。

[M4-I](devlog/2026-12-29-m4i-chunked-prefill.md) 新增選用的分段讀入。0.8B BF16 在 sm89 上以 64、128 分段均通過 18/18。128 組中，既有請求等下一步的中位數從 157.4 降至 119.9 ms。低精度必須對齊 64 個 token，預設關閉。

[M4-J](devlog/2026-12-29-m4j-serving-kernels.md) 新增 sm89 BF16 的選用服務設定。128 個新 token 搭配 512 個快取 token，注意力單項中位數從 221.7 降到 96.2 μs。加速組逐層 6/6、混批 18/18、HTTP 4/4。

[M4-K](devlog/2026-12-30-m4k-paired-http.md) 四輪共 112/112 筆合成 HTTP 請求成功。4070 SUPER、0.8B BF16 的 accelerated 對 local 吞吐中位數比為 Chatbot 2.60 倍、RAG 1.10 倍、Batch 1.33 倍。正式模型與 vLLM 對照尚未驗證。

### M4-K 後的驗收盤點

M4-A～K 是開發日誌的分段。以下按[計畫](PLAN.md#m4效能)與[最新決策](decisions/0001-models-and-performance.md)整理。

| 範圍 | 已驗證 | 尚缺 |
| --- | --- | --- |
| 長輸入 | M4-I 實作分段、取消、搶占重建及解碼穿插，sm89 BF16 在 64 與 128 兩種預算各 18/18 | 目標模型與完整長上下文測試 |
| 服務與核心 | M4-A～J 有選用的正規化、分段注意力、GDN、共用解碼圖，sm89 加速設定維持 18/18 | sm80、sm90 的核心選擇與驗證，27B 的 M1、M2。預設路徑未切換 |
| 固定工作負載 | M4-K 完成請求核對與三種 HTTP 工作負載，已在替身機對比兩種 Toboggan 設定 | 目標卡的 27B M0、fixture 與 vLLM 對照。暫無正式吞吐比 |

[硬體與重跑路徑](hardware.md) 分列 4070 SUPER、A100 和 H100 的證據。原型的 70% 只作參考，正式替換須同條件至少追平 vLLM。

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
