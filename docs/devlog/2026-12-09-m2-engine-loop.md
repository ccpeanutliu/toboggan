# 2026-12-09：M2 engine loop 與雙 cache

## 做了什麼

計畫 M2 列的項目都有了，全部是 reference 實作，在 Mac 的 CPU 上驗證：

- `engine/core/sequence.py`：`Sequence`、`SamplingParams`、`Batch`。`Batch.from_seqs` 把每條 sequence 還沒算的 token（`token_ids[num_computed:]`）攤平；prefill 與 decode 用同一個規則。
- `engine/cache/manager.py`：`PagedCacheManager`，介面照計畫第 5 節（`can_admit`、`allocate`、`free`、`view`、`snapshot_state`、`restore_state`）。
  - KV：每個 attention 層一塊 `[num_blocks, block_size, kv_heads, head_dim]`，sequence 的 block 依序串起來。
  - GDN state：每個 GDN 層一塊 `[num_slots, ...]`，一條 sequence 從進 running 到結束固定佔一個 slot，配出去時清成 0。
  - `check_idle()`：沒有 sequence 時確認兩個 pool 回到初始狀態（沒有遺失、沒有重複）。
- `engine/cache/view.py`：model 看到的 `CacheView` 介面（`starts`、`capacity`、`append_kv`、`gdn_state`、`forward_done`）。M1 的連續 cache（`SequenceCache`）與 paged 的 view 都實作它，model file 不知道背後是哪一種。
- `engine/core/scheduler.py`：`Scheduler`（`add`、`schedule`、`commit`），規則寫在檔案開頭：
  - 一次只回 prefill 或 decode；waiting 裡有放得進來的就先 prefill。
  - Admission control：照到達順序，放不下就留在 waiting，不跳過前面的。
  - decode 時 block 不夠就搶占最後進來的 sequence（recompute：歸還 block 與 slot，回到 waiting 最前面，之後連同已產生的 token 重新 prefill）。
  - 收 prefill 時多留下一次 decode 要用的 block，避免剛 prefill 完就被搶占。
  - 建構時確認 `max_model_len` 個位置放得進整個 KV pool，`add` 時確認 prompt 比 `max_model_len` 短，所以任何一條 sequence 單獨都跑得完，搶占一定能讓剩下的 sequence 前進，不會卡死。
- `engine/core/sampler.py`：`Sampler`，順序與語意照 vLLM v0.35.0（penalty → greedy → temperature → min_p → top-k/top-p → 取樣）。
- `engine/core/engine.py`：`LLMEngine`，`step()` 是 schedule → forward → logits → sample → commit。一個 batch 出錯時只結束這個 batch 的 sequence（`finish_reason="error"`）。
- Model file 改成吃多條 sequence 的 batch：投影、MLP、norm 一次算全部 token；attention 與 GDN 逐條 sequence 讀寫自己的 cache。回傳每條 sequence 最後位置的 hidden。
- `tools/m2_invariance.py`：用真實權重檢查「一起跑」與「單獨跑」的 greedy 輸出相同。

## 為什麼這樣做

- **Sampler 對 vLLM。** gateway 會把同一種 request 送給本引擎或 vLLM（M3），取樣行為要一樣。抓了 vLLM v0.35.0（2026-12-08 發布）`vllm/v1/worker/gpu/sample/` 的原始碼對照，只有亂數來源不同：vLLM 用 seed、位置與 token 算 murmur3 雜湊亂數，這裡每條有 seed 的 sequence 用自己的 `torch.Generator`。兩者都讓結果和 batch 的組成無關，但同一個 seed 產生的 token 不會和 vLLM 相同。這點在 M3 的相容性文件要寫明。
- **搶占用 recompute，不 swap。** GDN state 很大（27B 每條 146.8 MiB），swap 到 host 的成本高；recompute 只要重新 prefill，實作也簡單。
- **attention 與 GDN 逐條 sequence 做。** 這是 reference 實作，清楚優先；M4 換成 varlen 的加速 kernel 時，對這裡做等價測試。
- **SamplingParams 的預設值用 vLLM 的。** 模型建議的預設值（`generation_config.json`，計畫第 7 節的表）由 M3 的 API 層決定要不要套用。
- **保留 M1 的連續 cache。** greedy、layerdiff 這些工具繼續用它；它和 paged cache 實作同一個介面，測試裡用它當對照（同一段 prompt 兩種 cache 的 hidden 逐位元相同）。

## 過程中發現的事

- **一起跑和單獨跑在 CPU 上逐位元相同。** 投影是對整個 batch 一起做 matmul，原本擔心 batch 大小改變累加順序，讓 greedy 在差距很小的位置分歧。實測 tiny-config（fp32）與 0.8B 真實權重（fp32 與 bf16）都沒有分歧。GPU 上的 matmul kernel 會依形狀換演算法，這個結果不能延伸到 GPU：未驗證。
- **被搶占後重新 prefill，輸出仍相同。** 重新 prefill 走 chunk 演算法，原本逐步 decode 走單步演算法，兩者在 fp32 只差累加順序；tiny-config 在 pool 小到會搶占的設定下 greedy 輸出仍和單獨跑相同。
- **vLLM 的 temperature 下限。** vLLM 把 `0 < temperature < 0.01` 調成 0.01，所以只有 0 是 greedy；一開始照 `_SAMPLING_EPS` 寫成「小於 1e-5 就 greedy」，審查時對原始碼改正。
- **審查指出 tiny-config 的 greedy 測試可能是空的**（隨機權重下輸出若都一樣，batch 裡的列對調也測不出來）。實際看了 16 條輸出：15 條各不相同、多樣，1 條一直重複同一個 token。測試加了這兩項檢查。

## 審查後的修改

code-reviewer 審查了這一批（只讀程式，沒有跑測試）。scheduler 的 admission、搶占、終止、index 換算它逐條推過，沒有找到錯誤輸出、洩漏或重複歸還。處理如下：

- **必修：** sampler 的 top-k/top-p 改寫自 vLLM，但 `THIRD_PARTY.md` 沒有記、檔案開頭沒有版權聲明。已補（vLLM v0.35.0，Apache-2.0）。
- **必修：** 開發日誌與 status 沒有寫驗收結果。就是這一篇與 `docs/status.md` 的 M2 一節。
- **建議，已採用：**
  - `step()` 遇到中斷（`KeyboardInterrupt` 之類）也要結束這個 batch 的 sequence 再往外丟：GDN state 已部分更新，不能接著跑。
  - `restore_state` 只能回到已經算過的位置（`h.num_tokens <= num_computed`），並寫清楚 restore 之後呼叫的人要處理 token。
  - Scheduler 擋同一條 sequence 加兩次、同一個 batch commit 兩次；schedule 之後被 abort 的 sequence，commit 時丟掉結果（M3 的取消會用到）。
  - `generate()` 排不出 batch 卻還有 sequence 時丟例外，不空轉。
  - 測試加強：失敗的 step 之後，拿到同一批 slot 的 sequence 輸出要正確；1 萬個 request 要真的出現搶占、abort waiting 與 running 的 sequence、各種結束原因；連續搶占多條時保留到達順序；paged 與連續 cache 的對照把 block 打亂。
  - `tools/m2_invariance.py` 遇到輸出長度不同時不會當掉，報告列出 finish_reason 與沒比對的 prompt。
  - `new_cache` 移出 model file（改成 `SequenceCache.for_model`），model file 不再知道 cache 的配置方式。
- **查證後不改：** 審查懷疑 vLLM 先檢查長度再檢查 eos。v0.35.0 的 `vllm/v1/core/sched/utils.py` 的 `check_stop` 是先 eos、再 stop token、再長度，和這裡相同。

## 怎麼驗證的

Mac（Apple M4，CPU）。

```bash
make test
```

`159 passed`。M2 新增的測試：

- `tests/unit/test_cache_manager.py`：配置與歸還、slot 清零、block 的位置換算（打亂 free list）、snapshot 與 restore。
- `tests/unit/test_scheduler.py`：prefill 優先、seq 與 token 上限、照到達順序的 admission、各種結束條件、搶占（含連續搶占的順序）、收 prefill 時保留下一次 decode 的 block、誤用的防呆。
- `tests/unit/test_sampler.py`：參數檢查、penalty、min_p、top-k、top-p 的手算對照，取樣分布，有 seed 的取樣和 batch 組成無關。
- `tests/tiny/test_engine_loop.py`：M2 的兩項驗收，加上 paged 與連續 cache 逐位元相同、失敗與中斷只影響那個 batch、snapshot 後 restore 再算一次 logits 逐位元相同。

1 萬個 request 那一項的一次輸出（pool 48 個 block，每個 4 個位置；`max_num_seqs=32`）：

```
1 萬個 request：7851 步、搶占 324 次、abort {'waiting': 400, 'running': 6}、結束原因 {'length': 9408, 'stop': 186, 'abort': 406, 'max_model_len': 234}、100.7s
```

（`max_model_len` 那一項是 `length` 的子集。）

```bash
make lint
```

`All checks passed!`、`96 files already formatted`。

真實權重（替身模型 Qwen3.5-0.8B，CPU）：

```bash
uv run python -m tools.m2_invariance --config configs/proxy.qwen3_5_0_8b.toml --model qwen3_5_0_8b --dtype fp32 --max-tokens 64
uv run python -m tools.m2_invariance --config configs/proxy.qwen3_5_0_8b.toml --model qwen3_5_0_8b --dtype bf16 --max-tokens 64
```

| dtype | 相同 | 單獨跑 | 一起跑（max_num_seqs=8） |
| --- | --- | --- | --- |
| fp32 | 18/18 | 102s | 50s |
| bf16 | 18/18 | 98s | 67s |

超過 1024 token 的 2 個 prompt（`chat_long_doc` 6744 個、`raw_long` 11659 個）沒有放進比對，單獨跑太久。這是最終版程式的結果（審查修改之前跑的一次也是 18/18）。秒數是和其他背景工作同時跑時量的，只看相對大小。

未驗證：GPU 上的一起跑與單獨跑是否相同（GPU 的 matmul 會依 batch 大小換 kernel）；27B。

## 還沒做、接下來要做的

- GPU 上跑 `tools/m2_invariance.py --device cuda`（A100、H100，bf16）。這個工具已經在 bundle 裡，owner 下次送 GPU 時一起跑。
- M3：OpenAI-compatible server。API 層決定 `SamplingParams` 的預設值（`generation_config.json`），相容性文件要寫明有 seed 時取樣結果和 vLLM 不同。
- M4：decode 批次化（attention 與 GDN 目前逐條 sequence 跑）、chunked prefill、加速 kernel，並對這裡的 reference 做等價測試。
- M5、M6：prefix caching 與 MTP 會用到 `snapshot_state` 與 `restore_state`；目前只測了同一條 sequence 回到較早位置的情況。
