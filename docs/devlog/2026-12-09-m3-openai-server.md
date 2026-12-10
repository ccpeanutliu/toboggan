# 2026-12-09：M3 OpenAI 相容 server

## 做了什麼

`engine/server/` 是 OpenAI 相容的 HTTP server，以 `python -m engine.server --model <dir> ...` 啟動。

**Endpoint：** `/v1/chat/completions`（串流與非串流）、`/v1/completions`、`/v1/models`、`/health`、`/metrics`。

**Parser：** qwen3 reasoning parser 與 qwen3_coder tool parser。

**chat_template_kwargs：** `enable_thinking`、`reasoning_effort`、`preserve_thinking`，原樣傳給 chat template。頂層的 `reasoning_effort` 會換算成 `enable_thinking`，和 vLLM 相同。

**運維：**
- 佇列滿了回 503。
- client 斷線後，在下一個 engine step 之前釋放 cache。
- 每個 request 寫一行 log。
- metrics 用 `vllm:` 前綴。

| 檔案 | 內容 |
| --- | --- |
| `async_engine.py` | LLMEngine 在自己的 thread 跑，asyncio 端送 request、收 token、abort |
| `app.py` | FastAPI 路由、response 與串流 chunk 的組裝、斷線取消 |
| `protocol.py` | request 欄位、不支援欄位的處理、錯誤格式、sampling 預設值與檢查、max_tokens 的處理 |
| `parser.py` | Qwen3 的 reasoning 與 tool call 解析（串流與非串流共用） |
| `output.py` | 逐 token detokenize 與 stop 字串（移植自 vLLM） |
| `schema_coerce.py` | tool 參數依 JSON schema 轉型別（移植自 vLLM） |
| `messages.py` | 送進 chat template 前整理 messages（移植自 vLLM） |
| `metrics.py` | Prometheus metrics |
| `__main__.py` | CLI，flag 名稱照 `vllm serve` |

`tests/conformance/` 是驗收用的 harness，它會把 M0 從真實 vLLM 錄下的 fixture 拿來重播比對。fixture 還沒有，現在只有 harness 自己的測試。

## 為什麼這樣做

**規格從 vLLM 原始碼來，不是從文件或記憶。**
- 計畫第 9 節說相容性以 fixture 為準，但 fixture 要等 GPU 環境跑完 M0。
- 這一輪先讓一個 agent 讀 vLLM v0.35.0 的原始碼，整理出規格。內容包括錯誤格式、欄位預設值、chunk 順序、parser 語意、metrics 名稱與 bucket，每一點都附 `檔案:行號`。
- 讀原始碼推出來、沒有實際跑過的地方，列在 `docs/open-questions.md` 的「M3 新增」。fixture 回來後由 harness 逐項確認。

**parser 依 vLLM 的行為另寫，沒有移植。**
- vLLM 0.35 把各家 parser 改成一個通用的 grammar engine（`vllm/parser/engine/`，約 3000 行）。Qwen3 只是其中一份設定（`vllm/parser/qwen3.py` 的狀態轉移表）。
- 照搬 engine 會把一大塊用不到的通用程式碼帶進來，所以只照轉移表寫了 Qwen3 需要的狀態機（約 300 行）。
- 參數的 regex、換行的處理、型別轉換是直接移植的。
- 非串流的結果和 vLLM 相同。串流只有文字切法不同：tool call 在 `</function>` 時整個送出一次，vLLM 則先送名稱再逐段送 arguments。

**prompt 決定 parser 從哪個狀態開始。**
- Qwen3.5 的 chat template 預設不開 thinking，prompt 結尾是 `<think>\n\n</think>\n\n`。
- vLLM 看 prompt 裡最後出現的是 `<think>`、`</think>` 還是 turn 邊界，決定模型輸出從 reasoning 還是 content 開始（`parser_engine.py:279-289`）。本引擎照做。
- 少了這一步的話，沒帶 `chat_template_kwargs` 的 request 整段輸出都會被當成 reasoning。

**計畫刻意和 vLLM 不同的地方：**
- **不支援的欄位：** 回 400 並指出欄位名稱。vLLM 靜默忽略。值等於 OpenAI 預設值的欄位照常接受（`n=1`、`frequency_penalty=0` 等），因為不改變結果，而且很多 SDK 會帶。
- **`tool_choice`：** 只支援 `auto` 與 `none`。`required` 與指定函式回 400，由 gateway 改送 vLLM。

**和 vLLM 一樣、但容易以為不一樣的地方：**
- **max_tokens：** prompt 加 max_tokens 超過 context 時默默縮小 max_tokens，不報錯。只有 max_tokens 本身就超過 `max_model_len`，或 prompt 太長時，才回 400。
- **response 的 `model`：** 永遠是第一個 served name。
- **reasoning 欄位：** 名稱是 `reasoning`。歷史訊息裡 `reasoning` 和 `reasoning_content` 都接受。
- **pydantic 驗證錯誤：** 回 400，type 是 `"Bad Request"`。其他 request 錯誤的 type 是 `"BadRequestError"`，訊息結尾附 `(parameter=..., value=...)`。

**engine 在自己的 thread 跑。**
- 只有 engine thread 會動 engine 與 cache。asyncio 端把新 request 與 abort 放進有鎖的佇列，engine thread 在每一步之前處理。所以 abort 在下一步之前生效，cache 在一步之內歸還（計畫第 10 節）。
- 新 token 用 `loop.call_soon_threadsafe` 送回 asyncio 端。
- 長度、詞表等檢查在 `submit()` 當場做，錯誤直接回給 client，不用等 engine thread。
- server 關閉時，還沒結束的 request 全部 abort，cache 都會歸還。graceful drain 在 M7。

**sampling 預設值照 vLLM，不照計畫的表。**
- 計畫第 9 節的表分 thinking 與 non-thinking 兩組。vLLM 只讀 `generation_config.json`，不分模式；檔案沒有時用 OpenAI 預設值。
- 切換時行為要相同，所以照 vLLM。Qwen3.5-0.8B 沒有這個檔案。27B 要怎麼做需要 owner 決定（open-questions）。

**停止 token。**
- 模型 config 的 eos 是 `<|endoftext|>`，但 chat 以 `<|im_end|>` 結束，所以 server 兩個都停。
- 以 eos 結束時，那個 token 不轉成文字，但算進 `completion_tokens`，和 vLLM 相同。

**conformance harness 用「重播 engine」。**
- 每個 PR 都在 CPU 上跑，沒有真實權重。所以 harness 從 fixture 裡 vLLM 的輸出（reasoning、content、tool call）還原出模型原文，用 tiny 的 tokenizer 切成 token，逐 token 吐給 API 層。
- detokenize、stop 字串、parser、response 組裝都是本引擎自己做的，所以除了 schema，reasoning、content、tool call 的名稱與 arguments、finish_reason 的值也能比。
- 重播時 prompt 的起始狀態直接由 fixture 決定，有 reasoning 就從 reasoning 開始。tiny 的 chat template 和真實模型的不同，不能靠它判斷。

**CLI。**
- 接受計畫列的 vLLM flag 子集，加上幾個跑起來必需、和 vLLM 同名的：`--dtype`、`--max-num-seqs`、`--max-num-batched-tokens`、`--block-size`、`--num-gpu-blocks-override`、`--max-num-queued-reqs`、`--seed`、`--generation-config`。
- 其他 flag 在啟動時報錯並列出。
- 還沒實作的功能，flag 出現時也報錯，不靜默不做：`--enable-prefix-caching`（M6）、`--speculative-config`（M6）、`-tp` 大於 1（M5）。
- KV cache 的大小：GPU 上照 vLLM 的語意，`--gpu-memory-utilization`（預設 0.92，和 vLLM 相同）是這個 instance 佔整張卡的比例，不扣其他 process 用掉的。從中扣掉本 process 已佔用的、state slot 與 2 GiB 的保留量。這個保留量沒有 profile 過，GPU 上未驗證。CPU 上固定用 4 GiB。
- `--max-model-len` 照 vLLM 的 `human_readable_int_or_auto`：小寫是 10 進位（`32k` = 32000），大寫是 2 進位（`32K` = 32768）。`-1` 或 `auto` 表示放不下時自動降到放得下的長度。沒給時用模型的 `max_position_embeddings`，KV cache 放不下就啟動失敗，和 vLLM 相同。所以 Mac 上跑 0.8B 要給 `--max-model-len`，因為 4 GiB 只放得下 174,752 個 token。

## 過程中發現的事

- **vLLM 不支援的欄位一律忽略。** `OpenAIBaseModel` 是 `extra="allow"`。這和計畫的要求相反，gateway 整合時要注意，已列進 open-questions。
- **qwen3_coder 只有在 `--enable-auto-tool-choice` 時才會建立。** 只設 `--tool-call-parser` 而沒開 auto，request 帶 tools 又沒給 `tool_choice` 時，會被補成 `"auto"`，然後回 400。本引擎照做。
- **vLLM 結束時不輸出半個 UTF-8 字元。** detokenizer 只累積 `DecodeStream` 吐出的文字，最後沒拼完的 byte 直接丟掉。一開始的測試拿整段 `decode()` 比對，對不上，因為整段 decode 會把它變成 U+FFFD。改成照 vLLM。
- **vLLM 的 `DecodeStream` 用 prompt 結尾的 5 個 token 先 prime 過**（`get_decode_stream_seed`），第一個 token 的文字才和整段 decode 一致。
- **stop 字串同時命中好幾個時，選最早「結束」的那個**，不是最早開始的。改成照抄 `check_stop_strings`。
- **chat template 要的 tool call arguments 是 dict。** 用真實模型試 tool 結果回傳時才發現：client 送的 `arguments` 是 JSON 字串，Qwen 的 template 用 `|items`，直接丟進去會出錯。vLLM 在送進 template 之前會轉成 dict，不是合法 JSON 時改成 `{}` 讓對話能繼續（`_postprocess_messages`）。移植到 `messages.py`。
- **tiny tokenizer 的設定要跟真實模型一樣。** `<think>`、`<tool_call>` 在真實 tokenizer 是一般的 added token，不是 special token，所以 `skip_special_tokens` 不會拿掉它們，parser 才看得到。tiny 原本把它們設成 special token，已改正（`tests/support/tiny.py`）。
- **prometheus_client 新版的 counter `# TYPE` 行帶 `_total`。** harness 比 metric 名稱時要去掉 `_total`，因為 vLLM 用的版本可能不同。

## 審查後的修改

code-reviewer 審查了全部的 M3 改動。審查者的環境擋掉了 `uv`，所以結論來自讀碼與對照 vLLM 原始碼。必修 6 項。每一項我都先對照 vLLM v0.35.0 原始碼確認，再修改並補測試：

1. **`tool_choice="none"` 時，串流丟掉 tool call 之後的文字，非串流不會。** vLLM 在 none 時 suppress tool 事件，前後的文字都照常輸出。parser 只有在要回傳 tool call 時才暫存 call 之後的文字。測試：串流與非串流的對照加上 `keep_tool_calls=False`。
2. **被截斷的 tool call 整個丟掉。** 我原本以為 vLLM 也丟掉，那是錯的。`streaming_parser_engine.py:313-330` 在 finish 時補發 `TOOL_CALL_END`，`parser_engine.py:1241-1273` 把每個有名稱的 slot 都變成 ToolCall，arguments 只含已關閉的參數。qwen3 的設定不檢查名稱是否在 tools 裡（`validate_tool_names=False`），所以截在名稱中間時也會回傳部分名稱。已改成相同。真實模型 `max_tokens=12` 時回傳 `get_weather {}`、`finish_reason: "length"`。
3. **`chat_template_kwargs` 沒有過濾，直接展開進 HF `apply_chat_template`。**
   - client 可以帶 `return_tensors`、`truncation` 等參數改變 tokenize 的方式，帶 `chat_template` 可以換掉整個 template。
   - 現在 `chat_template` 回 400，和 vLLM 沒開 `--trust-request-chat-template` 時相同。HF 自己的控制參數直接拿掉。
   - 頂層的 `reasoning_effort` 改成蓋過 kwargs 裡的值，照 vLLM 的 `merge_kwargs`。
4. **只註冊了 `APIError` 的 handler。**
   - 其他例外會回 Starlette 的純文字 500。串流中出錯時連線直接斷掉，沒有 error chunk，也沒有 `[DONE]`。
   - 現在照 vLLM 的 `register.py` 與 `create_error_response`：`ValueError`、`TypeError`、`OverflowError` 和 jinja 的 `TemplateError` 回 400，`NotImplementedError` 回 501，其他回 500 JSON。訊息經過 vLLM 的 `sanitize_message`。
   - 串流中出錯時送出 error chunk，再送 `[DONE]`。
   - tools 的結構改用 pydantic 檢查（`type: "function"`、`function.name: str`、`parameters: dict | None`），和 vLLM 一樣回 400。
   - 順帶補上 vLLM 的 `isfinite` 檢查：`repetition_penalty` 與 `temperature` 是 NaN 時，訊息和 vLLM 相同。
5. **`--max-model-len 32k` 解析成 32768，vLLM 是 32000。** 移植了 `human_readable_int_or_auto`，見上一節。
6. **engine thread 結束的那一刻送進來的 request 永遠收不到結果。** `submit` 在鎖外檢查 `error`，thread 收完 pending 之後才放進來的 request 沒人處理。現在 thread 結束前在鎖內設 `_closed`，`submit` 也在鎖內檢查。

建議 8 項，採用的：
- client 在串流開始前就斷線時，generator 的 `finally` 不會執行，request 會跑到 max_tokens 才結束。ASGI spec 2.4 下送 header 失敗時，連 background task 也不會執行。所以改在 response 的 `__call__` 外收尾，`_finish` 可以重複呼叫。
- `--gpu-memory-utilization` 的預設值與語意改成和 vLLM 相同。
- 佇列滿了的 metric 改用 vLLM 的 `vllm:admission_rejections{model_name,reason}`，原本是自訂的 `llm_engine:requests_rejected`。
- `/v1/completions` 的 `logprobs: 0` 原本被當成 no-op 接受，但它的意思是要回傳 logprob，現在回 400。
- 刪掉沒用到的程式碼。

沒採用的建議（串流時 tool call 之後的文字、沒帶 tools 時的標記處理、`--max-num-queued-reqs` 等預設值、event loop 上的 tokenize）記在 [open-questions.md](../open-questions.md) 的「M3 新增」。

修改中發現 `test_non_stream_disconnect_frees_the_cache` 和時間有關：tiny 模型在閒置的 CPU 上 0.299 秒就產生完 240 個 token，剛好在 client 的 0.3 秒逾時之前。之前能過，是因為背景在跑 layerdiff，CPU 比較忙。現在測試裡每步加 10 ms 延遲。

## 怎麼驗證的

**Mac 上的測試**（2026-12-10，審查修正之後）：

```bash
make test
```

`311 passed, 1 skipped`。M2 結束時是 159 passed。skip 的是 `tests/conformance/test_fixtures.py`，因為還沒有 fixture。

```bash
make lint
```

`All checks passed!`、`121 files already formatted`。

測試分成幾部分：
- `tests/server/`（148 個）：parser 的狀態機與串流、非串流的對照、output processor、AsyncEngine 的並行、abort、503 與 engine 停止、API 的格式與錯誤、照稿輸出的 engine 接上 parser、CLI、message 整理。
- 用真的 uvicorn 與 socket 測斷線後 cache 回到 idle：串流與非串流各一個。
- `tests/conformance/test_harness.py`：用 `tools/record` 對本引擎錄一組 fixture 再重播，確認 harness 本身能抓到差異（改掉 reasoning 欄位名、改掉 tool call、改掉串流的 chunk 形狀，都會失敗）。

**真實模型的 smoke test**：Qwen3.5-0.8B，CPU fp32，`--max-model-len 8k --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`。輸出在 `work/m3/`，不進 repo。

- 審查前：
  - `/health` 回 200，`/v1/models` 正常。
  - 不開 thinking 時回 content。開 thinking 問數學題時回 reasoning 加 content，`reasoning_tokens` 是 179。
  - 「台北未來 2 天天氣？」帶 tools：回 `get_weather {"city": "台北", "days": 2}`，`finish_reason: "tool_calls"`。串流版本加 `include_usage` 也正常。
  - 把 tool 的結果送回去的第二輪：一開始失敗，原因是 arguments 要轉成 dict（見「過程中發現的事」），修正後正常。
  - `/v1/completions` 用 token id 陣列當 prompt 正常。
  - `/metrics` 有 `vllm:` 開頭的 metrics，每個 request 有一行 log。
- 審查修正後：
  - 沒給 `--max-model-len` 時啟動失敗，並提示用 `-1`。
  - `max_tokens=12` 截斷 tool call 時，回傳 `get_weather {}`、`finish_reason: "length"`。
  - `chat_template_kwargs.chat_template` 回 400，訊息和 vLLM 相同。
  - 不合法的 tool 定義回 400，type 是 `Bad Request`。
  - 頂層 `reasoning_effort: "none"` 蓋過 kwargs 裡的 `"high"`。
  - `/metrics` 有 `vllm:admission_rejections_total`，兩個 reason 都在。

**M3 驗收的兩項都還沒做，需要外部條件：**
- fixture 的 schema 比對要等 M0 在 GPU 環境錄好 fixture。harness 已備妥，fixture 放進 `tests/conformance/fixtures/` 後 `make test` 會自動比。
- gateway 整合測試要 owner 回答放在哪裡。

GPU 上的一切都未驗證。

## 還沒做、接下來要做的

1. **M3 驗收的兩項都要外部條件：**
   - fixture 比對要等 M0 在 GPU 環境錄好 fixture，解到 `tests/conformance/fixtures/` 後，`tests/conformance/test_fixtures.py` 會自動跑。
   - gateway 整合測試放在哪個 repo、coding agent 能不能執行，需要 owner 回答。
2. **open-questions「M3 新增」的項目要 owner 決定或 fixture 確認：** sampling 預設值、停止 token 的 `stop_reason`、串流 tool call 的切法、讀原始碼推出來的串流格式、`--enable-prefix-caching`。
3. **新增的相依套件要重建環境包的 Docker image：** `fastapi==0.166.0`、`uvicorn==0.56.0`、`prometheus-client==0.24.1`。
4. **GPU 上都未驗證：** KV cache 的大小計算、bf16 預設 dtype、CUDA 上的吞吐。
