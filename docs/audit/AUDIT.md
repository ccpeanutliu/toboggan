# Toboggan 架構審查 · 第一輪

2026-12-17 · Codex 獨立審查 · [原始碼 648ee55](https://github.com/ccpeanutliu/toboggan/tree/648ee5565fa4120219daad38cd78435f97867b90) · [重現腳本](repro.py) · [原始輸出](evidence.txt) · [需求與決策](CONTEXT.md)

**建議保留 M1–M3 的 CPU reference，先修驗收與請求生命週期，再優化 GPU。** 目前的量測會混淆排隊和計算，批次失敗後可能留下工作，線上短請求也能持續延後已開始的回答。僅憑目前的 bench PASS 無法判定可否替代 vLLM。正式模型、CUDA 吞吐、長時間穩定性和跨卡結果均未驗證。

## 一個請求怎麼走

| 邊界 | 目前值得保留的設計 | 審查重點 |
| --- | --- | --- |
| HTTP → AsyncEngine | HTTP 與單一 engine thread 分離，鎖內處理接收上限，取消由 engine thread 套用 | 取消以 step 為界。長 prefill 會拉長實際回收時間。慢 client 的輸出 queue 另無容量上限 |
| LLMEngine → Scheduler → Batch | 同步 step 易重播，先配置再 forward，commit 管理終止和回收 | 長短流量公平、部分加入、同一 step 的實際 token 預算 |
| CacheSpec → PagedCacheManager → model | KV block 和每序列 GDN slot 分離，保留 PyTorch reference 方便驗數值 | 狀態快照與 KV 邊界必須一致。邏輯分頁仍有 gather 成本 |
| model → sampler → stream | 模型和 HTTP 層可分別測試，出錯有批次回收路徑 | 每條序列抽樣後轉 Python 整數，GPU 同步成本待 profile |
| bench → accept → reports | 已有固定輸入、離線工件和可比較的原始計數 | 協定完成、輸出正確、服務達標必須分開判斷 |

## 已在 CPU 重現

使用 Windows Python 3.12.16、torch 2.15.0+cpu、httpx 0.29.0。使用真的 Scheduler、PagedCacheManager、LLMEngine、AsyncEngine 和 benchmark client，模型只回傳固定 logits，HTTP 用 MockTransport。結果能說明控制流程，無法量化真實模型的延遲。以下優先級為本輪建議。

### 1 · 高 · 失敗的 Batch 會留下請求

[`engine/core/engine.py` 68–74、110–122](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/core/engine.py#L110-L122) 的 `generate` 在逐筆驗證時同步加入 scheduler。詞表大小 4，送入 `[[1],[4]]`，第二筆丟 ValueError，第一筆仍在 waiting。兩筆 prompt 只附一份參數也相同。下一次只送 `[[3]]`，前次殘留請求也被算完。這會浪費運算，亦可能改變共享 RNG 的消耗順序。未觀察到回傳其他請求文字。此例針對同步 Batch API。

**修復驗收**　先完整配對、建構及驗證，再一次提交。失敗時驗證既有 waiting、running、cache 與 RNG 均未改變。第二批的執行序列 ID 必須只含預期的工作。加入「原本已有合法請求」測試，禁止用清空整個 scheduler 解決。

### 2 · 高 · Chatbot 持續被短工作延後

[`engine/core/scheduler.py` 82–86、155–187](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/core/scheduler.py#L82-L86) 每步先選 prefill。兩個 slot，一條要輸出 8 token 的對話已吐出 1 個。每步送進一條只需 1 token 的新請求，連續 64 步全部短請求完成，對話仍只有 1 個 token。停止注入後下一步才增為 2。只要該流量延續，就沒有 decode 進度保證。

同一實驗把 prefill 預算設為 4，單條 17 token prompt 一次算完 17。這符合目前未支援 chunked prefill 的設計，將預算當成顯存硬上限會低估尖峰。[`engine/server/__main__.py` 24、161–178](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/server/__main__.py#L161-L178) 目前為 activation 等保留固定 2 GiB，實際 OOM 風險待量測。

**修復驗收**　先在原有分批模式為 decode 設最大等待步數，也驗證新請求能前進。第二步再把每序列本步要算的 token 數寫進 Batch。現在 `Batch.from_seqs` 取全部未算 tokens，`Scheduler.commit` 直接把進度推到尾端，`LLMEngine.step` 每列都取樣。只改 scheduler 切片會造成中間 chunk 提早取樣或錯記進度。需同時驗證切片／不切片的 logits、KV、GDN、長度、取消和 recompute。參考 [vLLM V1 排程順序](https://github.com/vllm-project/vllm/blob/d19a47c93ce97535cfef8bb4931860017f34869c/vllm/v1/core/sched/scheduler.py#L879-L888) 和 [chunked prefill 策略](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill)。

### 3 · 高 · 伺服器把運算算成排隊

[`engine/server/async_engine.py` 179–185、233–238](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/server/async_engine.py#L179-L185) 先完成 step 才記錄 first_scheduled，隨後用相同時間戳 dispatch 第一個 token。[`metrics.py` 141–144](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/server/metrics.py#L141-L144) 再以此計算排隊和推論時間。注入 50 ms 模擬 forward，單 token 請求的 queue 和 TTFT 完全相同，inference 為 0。實際睡眠和執行緒排程會波動。此案例不表示外部 HTTP TTFT 一定失真。

**修復驗收**　在 scheduler 選定序列後、forward 前記錄本批派送時間，保留首個 token 完成和送到客戶端的獨立時間戳。用可控時鐘測單 token、多 token、半途取消與搶占，驗證運算延遲增加不會同步增加 queue。

### 4 · 高 · 串流缺結尾仍能通過 benchmark

[`tools/bench/client.py` 127–168](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/tools/bench/client.py#L127-L168) 看到非空 choices 就開始計時，收到 usage 後即使正常 EOF 前沒送 `[DONE]` 也可成功。完整串流、移除結尾的串流、空字串加 usage 且缺結尾的串流，三組皆為 `ok=True` 並留下 TTFT。[`tools/accept/pipeline.py` 124](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/tools/accept/pipeline.py#L124) 只檢查各級有成功且沒有失敗，無效結果可能進入報告。

**修復驗收**　強制區分協定成功、有效產出、效能達標。覆蓋缺 DONE、缺 usage、零 token、早停、尾段錯誤和空文字。保留首個 token 事件、首個可見文字、完整結尾三種時間。空文字可能是合法的 token 或解碼緩衝，不能一概當失敗。固定長度壓測另核對請求和實際 token 數，失敗仍須計入分母。

### 5 · 中 · GPU preflight 可選模式的 pass 不能證明 CUDA 可用

[`tools/accept/preflight.py` 101–138](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/tools/accept/preflight.py#L101-L138) 及 [原始測試第 83 行](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/tests/unit/test_accept.py#L83)。模擬沒有 nvidia-smi 為 skip，有裝置但 torch CUDA 不可用且 GPU 選填為 pass，改為必填為 fail。這解釋之前 WSL 的斷言失敗。此次只測公開 SHA，未推定 WSL 修補狀態。

**修復驗收**　獨立 mock 工具不存在、驅動查詢失敗、可列出裝置但 CUDA 不可用、CUDA 可用四種情境。分開呈現「允許繼續」和「已驗證能力」。正式報告要求 GPU 必填，加一次實際 device allocation 與運算。

## 靜態審查與後續架構

**KV 與 GDN**　[`manager.py` 185–222](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/cache/manager.py#L185-L222) 逐序列建立整段位置索引，每層以 `kp[idx], vp[idx]` 取出完整上下文。保留這條路徑作正確性基準。先用 profiler 比較不同上下文長度的索引建立、gather 配置量、SDPA、取樣及同步，再決定是否做直接吃 block table 的 kernel。不要把 gather 視為已證明的首要瓶頸。

**RAG 重用**　`snapshot_state`/ `restore_state` 管理 conv 與 recurrent，快照本身不代表同深度的 KV 仍有效。研究 [SGLang 的 token、window、state 元件](https://github.com/sgl-project/sglang/blob/0353a669f65f62d5d4373d0130c4037f936da4f8/python/sglang/srt/mem_cache/unified_radix_cache.py#L186-L193) 及 [checkpoint 邊界測試](https://github.com/sgl-project/sglang/blob/0353a669f65f62d5d4373d0130c4037f936da4f8/test/registered/unit/managers/test_mamba_checkpoint_depth.py#L155-L170)。先測兩條分岔對話在相同 token 前綴處恢復，核對 KV 深度、GDN 快照、私有尾塊和完整重算結果。再加入 evict、取消和引用計數檢查。模型、tokenizer、租戶或安全域不同時不能誤共用。

**DeepSeek 先做接入可行性**　目前 [config.py 16–17、146–151](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/engine/models/config.py#L146-L151) 限定 Qwen，server 直接呼叫 `load_qwen3_8`。[官方 config 8108c1f](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json) 有 `deepseek_v41_text`、40 層、128 滑動窗口、分層壓縮、384 個 routed experts 每 token 選 6，以及 FP8 量化和 FP4 expert 設定。不能沿用 Qwen4 的載入、記憶體和並行假設。先固定官方權重索引、tokenizer、推論 reference 及對照版本，盤點各卡權重／量化 scale／狀態／通信／暫存，再選 TP、EP 或替代精度。先驗單層與短序列，再評估 H200 多卡配置。尚未證實能放下或支援任何指定拓撲。

## 如何判定 ≥ vLLM

以下為建議驗收契約。正式 SLO、流量及統計容忍度尚待確認。同卡型、卡數、模型 revision、tokenizer、精度、量化、上下文、採樣、輸入與到達序列分開記錄。保留暖機、cache 冷熱、軟體映像 digest、原始事件及失敗。vLLM 為基準，SGLang 為額外對照。

| 情境 | 需增補的測試 | 放行比較 |
| --- | --- | --- |
| Chatbot | 多輪請求持續到達，中間穿插長 prompt、取消及慢 client | 同負載 TTFT、TPOT、ITL p50/p95/p99，違約率，符合 SLO 的成功請求數每秒 |
| RAG | 同一批文件依固定前綴比例，分冷啟動、暖快取與壓力淘汰 | 正確性先行，再比各組 TTFT、TPOT、吞吐、實際重算 token 和峰值記憶體 |
| Batch | 固定混合長度資料集、併發掃描、部分失敗與重試 | 有效輸出 token/s、完成整批時間、成功率和遺漏／重複 ID |

原本 [workloads.py 1–34](https://github.com/ccpeanutliu/toboggan/blob/648ee5565fa4120219daad38cd78435f97867b90/tools/bench/workloads.py#L1-L34) 的獨立隨機輸入可保留做冷快取對照。100K 只有 4 筆，適合冒煙測試。先確認正確性與成功率，再逐情境要求吞吐 ≥ 基準、延遲及完成時間 ≤ 基準。對照組重複跑並交錯順序，樣本不足或不確定性跨過門檻則標為待驗證。禁止用平均值抵銷單一工作負載的退步。

## 建議工作順序

1. **驗收可信度**。補第 3、4、5 項回歸，建立 Qwen3.8 專用 M0 設定。原有 `configs/m0.{a100,h100}.example.toml` 仍引用 Qwen4，勿直接當本輪清單。取得正式機 gap、golden、fixture 與原始事件。
2. **請求正確性**。以第 1、2 項的最小測試開始，先解決殘留及進度，再切片。保留單執行緒對 cache 的寫入權。遵守 M0 和替身模型例外的範圍。
3. **效能與第二模型**。先在 4070 SUPER 用小模型驗證 CUDA 路徑，再上正式單機做 profile。DeepSeek 先做權重與狀態盤點。正式實作前驗證 reference 與授權，保留 Qwen 的既有測試。
