# 自製 LLM Inference Engine 實作計畫（Qwen3.8 / Qwen4）

Dec 8, 2026 · @Peanut

> 現行順序見 [Roadmap](ROADMAP.md) 和 [0002](decisions/0002-muse-before-deepseek.md)。M5 為 [Muse Glimmer 1.5](M5-MUSE.md)，DeepSeek 後移。這份文件保留原始規劃。2026-12-17 更新的[模型順序與正式效能門檻](decisions/0001-models-and-performance.md)優先於本文對 Qwen4 和 90% 的描述。換機接手請讀 [HANDOFF.md](HANDOFF.md)。

## 1. 目的與範圍

本專案是一個只支援指定模型的 LLM inference engine，讓新模型發布當天就能在 A100、H100、H200 上用到我們需要的功能。最終目標是在我們使用的模型上取代 vLLM，成為 prod engine；vLLM 保留為效能基準與 fallback。本引擎對外行為與 vLLM 相容，切換與回退時 gateway 只需改 upstream。

**目標**

- 第一批模型：先 Qwen3.8-27B，後 Qwen4-35B-A3B，都先做純文字。
- 新模型 onboarding 快：加一個模型主要是寫一個模型檔，外加少數新 kernel。
- 正確性可證明：每個模型都對 HF transformers reference 做逐層比對。
- 與 vLLM 可互換，達標後取代：OpenAI-compatible API、tool calling 與 reasoning 輸出格式、metrics 名稱全部對齊。
- 具備上 prod 的最小功能：continuous batching、prefix caching、metrics、graceful drain。

**非目標**

- 通用模型支援、非 NVIDIA 硬體、LoRA、beam search、pipeline parallel。
- 影像與影片輸入，M8 之前不做。
- 在每個模型上都贏過 vLLM。效能門檻見成功標準。

**成功標準**（數字是建議值，owner 可調整）

| 項目 | 標準 |
| --- | --- |
| 正確性 | 每層 hidden state 對 HF reference 的相對誤差 < 1e-2（bf16）；greedy decode 前 256 token 完全一致 |
| Onboarding 速度 | 同架構家族的新 checkpoint：1 個工作天內通過驗收。含新 op 的新架構：5 個工作天內 |
| 可互換性 | 同一組 gateway 整合測試，對本引擎與對 vLLM 都通過 |
| 效能 | 原型（M4）：同硬體、同 workload 下吞吐量達 vLLM 的 70%。取代 vLLM 前：吞吐量、TTFT、TPOT 都達 vLLM 的 90% 以上，並通過 M7 的 soak test |
| 程式規模 | 核心 engine（不含 kernel 與測試）維持在 1 萬行 Python 以內 |

## 2. 目標模型規格

兩個模型都是 Gated DeltaNet（GDN）與 attention 以 3:1 交錯的混合架構，所以 engine 要同時管理隨長度成長的 KV cache 與固定大小的 recurrent state。Qwen4 另外多了 sparse attention、MoE、n-gram embedding 與 gated residual。

| 項目 | Qwen3.8-27B | Qwen4-35B-A3B |
| --- | --- | --- |
| model\_type | hub tag 為 `qwen3_5`（以 config.json 為準） | `qwen4_moe` |
| 參數量 | 27B dense | 35B（每 token 3B active）+ 20B n-gram + 2B MTP |
| 層數 / hidden size | 64 / 5120 | 40 / 2048 |
| Layout | 16 × (3 × (GDN → FFN) → 1 × (Gated Attention → FFN)) | 10 × (3 × (GDN → MoE) → 1 × (QSA → MoE)) |
| GDN | 48 V heads、16 QK heads、head dim 128 | 32 V heads、16 QK heads、head dim 128 |
| Attention | Gated Attention：24 Q / 4 KV heads、head dim 256、RoPE dim 64 | QSA：16 Q / 2 KV heads、head dim 256、RoPE dim 64 |
| Sparse indexer | 無 | MQA，4 Q heads + 1 shared key head、head dim 128。每 4 token 一個 block，每個 query 取 top 512 blocks（2,048 tokens）加上目前未滿的 block |
| FFN / MoE | FFN intermediate 17,408 | 256 experts，每 token 8 routed + 1 shared，expert intermediate 512 |
| 位置編碼 | partial RoPE（factor 0.25、theta 1e7、mrope\_interleaved），YaRN 可選 | RoPE dim 64，其餘以 config 為準 |
| 其他元件 | 無 | Gated residual（4 branches、bottleneck rank 256）；n-gram embedding 10M entries，在 layer 2 加入 |
| MTP | 有，multi-step 訓練 | 1 層、2B，multi-step 訓練 |
| Context | 262,144 原生，YaRN 可到 1,000,000 | 1,048,576 原生 |
| Vocab | 248,320（padded） | 248,320（padded） |
| KV cache / token（bf16） | 64 KiB | 20.625 KiB（含 indexer key） |
| 權重大小 | bf16 約 54–56 GB（由參數量估算） | BF16：72.7 GB + n-gram 41 GB。FP8：39.7 GB + n-gram 20.5 GB |
| Tokenizer | HF processor | 需要 `tiktoken` 與 `trust_remote_code`；Jinja template 放在 `tokenizer-compat/`，只供相容 |
| Thinking 控制 | `enable_thinking`；`reasoning_effort` = xhigh（預設）/ medium / low | `reasoning_effort` = xhigh / high（預設）/ low / off |
| vLLM parser 名稱 | tool：`qwen3_coder`；reasoning：`qwen3` | tool：`qwen4`；reasoning：`qwen4` |
| License | Apache-2.0 | Apache-2.0 |

來源：[Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)、[Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[vLLM Qwen4 day-0 blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)、[vLLM recipe：Qwen4](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)、[vLLM recipe：Qwen3.8](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)、[Raschka 架構圖：Qwen4](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/)。

**Cache 大小的推導**

- Qwen3.8 KV：16 層 × 4 KV heads × 256 × 2（K 與 V）× 2 bytes = 64 KiB / token。
- Qwen4 KV：10 層 × 2 KV heads × 256 × 2 × 2 bytes = 20 KiB，加上 indexer key 10 層 × 128 × 2 bytes ÷ 4 = 0.625 KiB。
- GDN state（估算，以 reference 實作的 state shape 為準）：每層每條 sequence 約 V heads × 128 × 128 個元素。Qwen3.8 約 75 MB（bf16），Qwen4 約 31 MB。
- 一條 sequence 的 GDN state 約等於 Qwen3.8 上 1,150 個 token 的 KV。所以並發數受 state slot 數量限制，prefix cache 的 state checkpoint 也不便宜。

**vLLM 目前的支援狀況**

- Qwen4-35B-A3B：vLLM 在 2026-12-04 發布當天就支援，列出的 NVIDIA 硬體是 Blackwell 與 Hopper，包含 H100 與 H200。A100（Ampere）不在清單內。
- vLLM 的 NVFP4 KV cache 需要 SM89、SM90、SM10x 或 SM12x，A100（SM80）用不了。
- vLLM 把 n-gram 表放在 pinned host memory，MTP 每步 draft 3 個 token，單一請求平均接受 2.25 個。
- Qwen3.8-27B：需要 vLLM ≥ 0.17.0 與 transformers ≥ 5.8.0，recipe 只驗證過純文字 serving。
- 結論：H100 與 H200 上 vLLM 已經可用，本引擎在那裡的價值是可掌控與精簡。A100 才是功能缺口，M0 要先實測確認缺口的範圍。

## 3. 硬體矩陣

A100 是最低共同標準：BF16 權重加上 PyTorch 或 Triton kernel 的路徑必須在三種 GPU 上都能跑。Hopper 專屬的 FP8 與較快的 kernel 只當加速選項，不能是唯一路徑。

| GPU | 架構 | VRAM | Qwen3.8-27B | Qwen4-35B-A3B |
| --- | --- | --- | --- | --- |
| A100 | Ampere（SM80） | 80 GB | bf16 單卡，剩約 24 GB 給 cache | BF16 單卡只剩約 7 GB，預設用 TP=2；每台 4 張可放兩個 replica。n-gram 表放 host |
| H100 | Hopper（SM90） | 80 GB | bf16 單卡，剩約 24 GB 給 cache | FP8 單卡（39.7 GB）。BF16 用 TP=2 |
| H200 | Hopper（SM90） | 141 GB | bf16 單卡 | BF16 單卡（72.7 GB），n-gram 表可放 GPU 或 host |

Qwen4 的 n-gram 表放 host 時需要 pinned RAM：BF16 41 GB，FP8 20.5 GB。

**Cache 預算公式**

```
可用 cache = VRAM − 權重 − runtime 開銷（先抓 3 GB，M0 實測修正）
          = state slot 數 × 每條 sequence 的 GDN state
          + KV token 數 × 每 token 的 KV 大小
```

例：Qwen3.8-27B 在 H100 上約有 22 GB 可用。開 32 個 state slot 用掉約 2.4 GB，剩下約 19.6 GB，可放約 30 萬 token 的 KV。這些是估算值，M1 之後用實測取代。

**Kernel 路徑**

| 元件 | 參考版（必做，三種 GPU 都跑） | Hopper 加速 | Ampere 加速 |
| --- | --- | --- | --- |
| Dense / gated attention | PyTorch `scaled_dot_product_attention` | FlashAttention 3 或 FlashInfer | FlashAttention 2 或 FlashInfer |
| GDN prefill（chunked） | 純 PyTorch | fla 的 Triton kernel | fla 的 Triton kernel |
| GDN decode（單步） | 純 PyTorch matmul | 同參考版，放進 CUDA graph | 同參考版，放進 CUDA graph |
| QSA（indexer、block 選擇、attention） | 純 PyTorch：top-k、gather、SDPA | 自寫 Triton，或 FlashInfer | 自寫 Triton |
| MoE | 逐 expert mask 加 matmul | grouped GEMM | grouped GEMM |
| 權重 dtype | BF16 | FP8 checkpoint | BF16 |
| KV cache dtype | BF16 | FP8；NVFP4 列為後續選項 | BF16 |

加速欄是計畫，不是已驗證的事實。各 library 在 SM80 與 SM90 上實際支援哪些 op，由 M0 實測決定。

## 4. 架構總覽

Engine 分成四層：serving、engine loop、model 與 kernel、CacheManager。和一般 Transformer 引擎最大的差別是 CacheManager 同時管理 paged KV pool 與 GDN state slot pool。

*Diagram: 上排收請求、第二排回傳 token，底層由雙 pool 的 CacheManager 支撐 (engine 架構 · 9 個元件加 CacheManager)*

虛線表示 verification harness 離線檢查 model 與 kernel，不在 request 路徑上。Scheduler 排入每個 batch 前會先向 CacheManager 確認空間。

**一個 request 的路徑**

1. API 收到 request，Frontend 套 chat template 並 tokenize。
2. Scheduler 把 sequence 放進 waiting queue，有空間時向 CacheManager 要 KV block 與 state slot。
3. 每一步 Scheduler 組一個 batch（prefill 或 decode），交給 ModelRunner。
4. ModelRunner 呼叫 model file 的 forward。Model file 透過 kernel registry 取得實作，kernel 讀寫 cache。
5. Sampler 取樣出 token；有開 MTP 時先驗證 draft。
6. Output pipeline 做 detokenize，切出 reasoning 與 tool call，用 SSE 回傳。
7. Sequence 結束時 CacheManager 回收 block 與 slot。

**技術選型**

- Python 3.12、PyTorch、Triton。API 用 FastAPI 與 uvicorn。
- 單一 process：asyncio 處理 API，另一條 thread 跑 engine loop。Tensor parallel 用每張 GPU 一個 worker process。
- 依賴全部 pin 版本，用 `uv` 管理。

**Repo 結構**

```
engine/
  api/          # FastAPI server、OpenAI schema、SSE
  frontend/     # tokenizer、chat template、reasoning 與 tool parser
  core/         # sequence、scheduler、sampler、engine loop
  cache/        # paged KV pool、state slot pool、host tables、prefix index
  models/       # qwen3_8.py、qwen4.py
    layers/     # gdn、attention、qsa、moe、gated_residual、ngram、mtp
  kernels/      # registry.py、reference/、triton/、vendor/
  parallel/     # tensor parallel worker
  loader/       # safetensors 載入、dtype 處理
tools/
  golden/       # 用 HF transformers 產生 reference 輸出
  layerdiff/    # 逐層比對
  bench/        # workload 與 vLLM 對照
tests/
  unit/         # kernel 與元件
  tiny/         # tiny-config 模型，CPU 可跑
  gpu/          # 真實權重，需 GPU
  conformance/  # API 與 vLLM 對照
docs/
  gap-report.md  onboarding.md  hardware.md  status.md  open-questions.md
```

## 5. 核心介面

四個介面決定了新模型能多快加進來：Model、CacheManager、Scheduler、kernel registry。先把這四個定下來，其他元件都可以之後重寫。下面是骨架，欄位可在 M1 與 M2 調整，但邊界不要動。

```python
# core/sequence.py
@dataclass
class Sequence:
    seq_id: int
    token_ids: list[int]
    num_computed: int          # 已經進過 forward 的 token 數
    kv_blocks: list[int]       # paged KV block id
    state_slot: int | None     # GDN state slot
    sampling: SamplingParams
    status: Literal["waiting", "running", "finished"]

@dataclass
class Batch:
    seqs: list[Sequence]
    input_ids: Tensor          # [total_tokens]，所有 sequence 攤平
    positions: Tensor
    cu_seqlens: Tensor         # 每條 sequence 在攤平後的邊界
    is_prefill: bool

# cache/spec.py：每個模型宣告自己需要的 cache
@dataclass
class CacheSpec:
    kv_layers: int
    kv_bytes_per_token: int
    state_shapes: list[tuple[int, ...]]   # 每個 GDN 層的 state 與 conv state
    aux_bytes_per_block: int              # 例：QSA indexer key
    host_tables: dict[str, int]           # 例：{"ngram": bytes}

# cache/manager.py
class CacheManager(Protocol):
    def can_admit(self, seq: Sequence, new_tokens: int) -> bool: ...
    def allocate(self, seq: Sequence, new_tokens: int) -> None: ...
    def free(self, seq: Sequence) -> None: ...
    def view(self, batch: Batch) -> CacheView: ...          # kernel 用的 block table 與 slot index
    def snapshot_state(self, seq: Sequence) -> StateHandle: ...   # prefix cache、MTP 回滾
    def restore_state(self, seq: Sequence, h: StateHandle) -> None: ...

# models/base.py
class Model(Protocol):
    cache_spec: CacheSpec
    def forward(self, batch: Batch, cache: CacheView) -> Tensor: ...   # 回傳每條 sequence 最後位置的 hidden
    def logits(self, hidden: Tensor) -> Tensor: ...
    def mtp_draft(self, hidden: Tensor, k: int) -> Tensor: ...        # 沒有 MTP 的模型可不實作

# core/scheduler.py
class Scheduler(Protocol):
    def add(self, seq: Sequence) -> None: ...
    def schedule(self) -> Batch | None: ...                # 一次只回 prefill 或 decode 其中一種
    def commit(self, batch: Batch, new_tokens: list[list[int]]) -> None: ...

# kernels/registry.py
@register("gdn_decode_step", impl="reference")             # 每個 op 一定要有 reference
@register("gdn_decode_step", impl="triton", arch={"sm80", "sm90"})
def ...

K = resolve(arch=detect_arch(), prefer=["vendor", "triton", "reference"])
y = K.gdn_decode_step(q, k, v, beta, gate, state)
```

**邊界規則**

- Model file 只能透過 `K.<op>` 呼叫運算，不能直接 import Triton、FlashAttention 或 FlashInfer。
- Model file 不知道 batching 與記憶體配置，只吃 `Batch` 與 `CacheView`。
- Scheduler 不知道模型架構，只看 `CacheSpec` 的數字。
- 每個 op 的 reference 實作是規格；加速實作必須對它通過等價測試才能註冊。
- `snapshot_state` 與 `restore_state` 從 M2 就要存在，因為 prefix caching 與 MTP 回滾都靠它。

## 6. Milestones

九個 milestone 依序進行，每個都要通過驗收才算完成。M5 只依賴 M2，可以和 M3、M4 平行；M6 依賴 M2；M7 依賴 M3。

### M0：基準與缺口實測

不寫 engine 程式，先拿到事實。Agent 負責寫腳本，owner 打包送進 GPU 環境執行，帶出結果後 commit 回 repo。vLLM 對照用的 image 與權重也要一併送進去。

- 在 H100 用 vLLM 跑 Qwen3.8-27B 與 Qwen4-35B-A3B-FP8，記錄吞吐量、TTFT、TPOT。這組數字是後續 70% 門檻的基準。
- 在 A100 用同樣的 vLLM image 跑兩個模型，記錄哪些能跑、哪些失敗、錯誤訊息是什麼。
- 用 HF transformers 對 20 個固定 prompt 產生 golden：每層 hidden state、最終 logits、greedy 輸出，bf16 與 fp32 各一份。
- 錄下 vLLM 對一組標準 request 的完整 response 與 `/metrics` 輸出，當作相容性 fixture。
- 驗收：`docs/gap-report.md`、`golden/`、`tests/conformance/fixtures/`、baseline 數字表。

### M1：Qwen3.8-27B 單一 sequence 的正確 forward

- Weight loader（safetensors）、tokenizer、chat template。
- Reference kernel：attention、GDN 單步與 chunk、RMSNorm、partial RoPE、gated attention 的 gate。
- `tools/layerdiff`：hook 每一層，報告第一個超過容忍值的層。
- Tiny-config 測試：用相同架構、縮小維度、隨機權重的模型，在 CPU 上對 HF reference 比對。
- 驗收：tiny-config 在 fp32 下誤差 < 1e-5；真實權重逐層誤差達標；greedy 256 token 與 HF 一致；A100 與 H100 都通過。

### M2：Engine loop 與雙 cache

- Sequence、Scheduler（prefill 與 decode 分批）、Sampler、engine loop。
- CacheManager：paged KV pool、state slot pool、`snapshot_state` 與 `restore_state`。
- Admission control：空間不足時 sequence 留在 waiting，不能 OOM。
- 驗收：混合長度的 N 條 sequence 一起跑，greedy 輸出與逐條單獨跑相同；跑完 1 萬個 request 後兩個 pool 回到初始狀態。

### M3：OpenAI-compatible server

- `/v1/chat/completions`（streaming 與非 streaming）、`/v1/completions`、`/v1/models`、`/health`、`/metrics`。
- Reasoning parser 與 tool parser，行為對齊 vLLM 的 `qwen3` 與 `qwen3_coder`。
- `chat_template_kwargs`：`enable_thinking`、`reasoning_effort`、`preserve_thinking`。
- 驗收：M0 的 fixture 全部通過 schema 比對；gateway 整合測試通過。

### M4：效能

- Decode 用 CUDA graph、chunked prefill、加速 kernel（fla Triton、FlashAttention 或 FlashInfer）。
- `tools/bench`：固定 workload，可同時打本引擎與 vLLM。
- 驗收：H100 上吞吐量達 M0 baseline 的 70%；A100 上的數字寫入 `docs/hardware.md`；加速後 M1 與 M2 的驗收仍然通過。

### M5：Qwen4-35B-A3B（歷史方案，已由 [Muse 計畫](M5-MUSE.md) 取代）

- MoE：先 reference，再 grouped GEMM。
- QSA：indexer、block 選擇（top 512 blocks 加目前未滿的 block）、block gather、attention。
- N-gram embedding（host table、pinned memory）、gated residual、tiktoken tokenizer、`qwen4` parser。
- Tensor parallel（TP=2）。A100 與 H100 的 BF16 都需要，所以放在這個 milestone。
- 驗收：正確性標準同 M1；H200 單卡、H100 TP=2、A100 TP=2 三種配置都跑通。A100 跑通是本專案相對 vLLM 最主要的交付。

### M6：Prefix caching 與 MTP

- Prefix cache：KV block 以內容 hash 重用；GDN state 每 N 個 token 存一個 checkpoint，N 可設定。
- MTP speculative decoding：每步 draft 3 個 token。Draft 前先 `snapshot_state`，被拒絕時 `restore_state`。
- 驗收：命中 prefix 與未命中的 greedy 輸出相同；MTP 開與關的 greedy 輸出相同；接受率與命中率有 metrics。

### M7：Prod hardening

- Graceful drain、request timeout 與 client 斷線取消、結構化 log、Docker image、K8s probe。
- CLI flag 與 metrics 名稱對齊 vLLM（見第 9 節）。
- 驗收：24 小時 soak test 無記憶體成長、無卡住的 request；在 gateway 後與 vLLM 互換時只改 image 與 model 名稱。

### M8：選配與演練

- FP8 權重與 FP8 KV cache（Hopper）、vision encoder。
- Onboarding 演練：照第 7 節的 runbook 加入下一個 Qwen checkpoint，計時並把卡關點寫回 runbook。

## 7. 新模型 onboarding runbook

新模型進來時照這十步做，前八步完成就可以對內提供服務，效能調校排在最後。

1. 讀 model card 與 `config.json`，對照 kernel registry 列出缺少的 op 與缺少的 cache 類型。
2. 找到 reference 實作：先找 transformers 的 modeling 檔，再找 vLLM 的 model 檔。記下檔案路徑與 commit。
3. 用 `tools/golden` 產生真實權重的 golden，並建立該架構的 tiny-config。
4. 寫 model file。缺的 op 先寫 reference 實作，不寫加速版。
5. 跑 `tools/layerdiff` 直到通過：先 tiny-config（CPU、fp32），再真實權重（GPU、bf16）。
6. 驗證 tokenizer、chat template、reasoning parser、tool parser：用 model card 的範例做 round-trip。
7. 跑 engine 整合測試：batch 一致性、cache 回收。
8. 跑小型 eval（建議 200 題），分數與 HF reference 的差距要在雜訊範圍內。
9. 加速 kernel 與效能基準，可以延後。
10. 更新 `docs/hardware.md` 與 `docs/status.md`。

**Day-0 必須可用的功能**

| 功能 | Day-0 | 可延後 |
| --- | --- | --- |
| 純文字 chat、streaming | 必須 |  |
| Thinking 控制與 reasoning 輸出 | 必須 |  |
| Tool calling | 必須 |  |
| A100、H100、H200 都能跑 | 必須（reference kernel 即可） | 加速 kernel |
| Prefix caching |  | 一週內 |
| MTP speculative decoding |  | 一週內 |
| 影像與影片輸入 |  | 有需求時 |

## 8. 測試與驗證策略

正確性靠五層測試保證，其中前兩層不需要 GPU，每個 PR 都要跑。

| 層級 | 測什麼 | 在哪跑 |
| --- | --- | --- |
| Kernel 等價 | 每個加速 kernel 對 reference kernel，隨機輸入、各種長度與 batch 組合 | Reference 在 CPU；加速版在 A100 與 H100 |
| Tiny-config | 同架構、小維度、隨機權重，逐層對 HF reference，fp32 | CPU，每個 PR |
| Golden | 真實權重逐層 diff 與 greedy 輸出 | GPU，nightly |
| Engine 不變性 | Batch 組成、prefix cache 命中、MTP 開關、TP 數量都不改變 greedy 輸出 | Tiny-config 在 CPU；真實權重 nightly |
| API conformance | 對 M0 錄下的 vLLM fixture 做 schema 與欄位比對 | CPU，每個 PR |

**容忍值**

- fp32 tiny-config：相對誤差 < 1e-5。
- bf16 真實權重：每層相對誤差 < 1e-2，最終 logits 的 top-1 一致。數字在 M1 依實測調整並寫死在測試裡。
- 誤差超標時，先在 fp32 重跑同一層，分辨是邏輯錯誤還是精度累積。

**效能基準 workload**

- 512 input / 2,048 output，並發 1、32、64。
- 8K input / 1K output，不命中 cache，並發 1 與 32。
- 長 context：100K input / 1K output，並發 1。
- 前兩組與 vLLM 官方 Qwen4 文章用的 workload 相同，方便對照。
- 每筆結果記錄 GPU 型號、權重 dtype、TP 數、commit。

**Smoke eval**

200 題的固定題組，比較本引擎與 HF reference 的分數。用途是抓出逐層 diff 看不到的問題，例如 chat template 或 sampling 預設值錯誤。

## 9. vLLM 相容性契約

相容性的定義是 M0 從真實 vLLM 錄下的 fixture，不是文件或記憶。下面是 fixture 至少要涵蓋的範圍。

**Endpoints**

- `/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`。

**Request 欄位**

- `model`、`messages`、`tools`、`tool_choice`、`stream`、`stream_options`、`stop`、`seed`、`max_tokens`、`max_completion_tokens`。
- Sampling：`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`repetition_penalty`。
- `chat_template_kwargs`：`enable_thinking`、`reasoning_effort`、`preserve_thinking`。
- 不支援的欄位回 400 並指出欄位名稱，不能靜默忽略。

**Response**

- Streaming chunk 格式、`usage`、`finish_reason`、reasoning 欄位名稱、`tool_calls` 格式，全部以 fixture 為準。
- Parser 行為對齊 vLLM：Qwen3.8 用 `qwen3_coder`（tool）與 `qwen3`（reasoning），Qwen4 用 `qwen4`。

**Sampling 預設值**（兩個模型相同，實作時讀 `generation_config.json`）

| 模式 | temperature | top\_p | top\_k | presence\_penalty |
| --- | --- | --- | --- | --- |
| Thinking | 1.0 | 0.95 | 20 | 0.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 1.5 |

**CLI flags**

- 接受與 vLLM 同名的子集：`--model`、`--served-model-name`、`--host`、`--port`、`--max-model-len`、`--tensor-parallel-size`、`--gpu-memory-utilization`、`--enable-prefix-caching`、`--enable-auto-tool-choice`、`--tool-call-parser`、`--reasoning-parser`、`--speculative-config`。
- 不支援的 flag 在啟動時報錯並列出。

**Metrics**

- Prometheus 格式，名稱沿用 vLLM 的 `vllm:` 前綴，清單以 M0 抓到的 `/metrics` 為準。
- 至少包含：running 與 waiting request 數、TTFT、end-to-end latency、prompt 與 generation token 計數、KV cache 使用率。
- 本引擎專屬的 metrics 用另一個前綴：state slot 使用率、prefix cache 命中率、MTP 接受率。

## 10. Prod 需求

作為精簡版 prod，本引擎保留排程、快取與運維必需的功能，砍掉所有為通用性而存在的功能。

**保留**

- Continuous batching、chunked prefill、admission control。
- 雙 pool cache、prefix caching、MTP speculative decoding。
- CUDA graph、tensor parallel。
- Health check、graceful drain、metrics、結構化 log。

**砍掉**

- AMD、Ascend 與其他硬體後端。
- LoRA、beam search、guided decoding、pipeline parallel、embedding 與 rerank endpoint。
- GGUF、AWQ、GPTQ 等量化格式，只認 BF16 與 FP8。
- 影像與影片輸入，直到 M8。

**運維要求**

- Readiness：權重載入與 CUDA graph warmup 完成後才回 ready。
- 過載：waiting queue 有上限，超過時回 503，讓 gateway 改送 vLLM。
- Fallback：gateway 把 vLLM 設為同一個 model 的備援 upstream。
- 取消：client 斷線後，一個 engine step 內釋放該 sequence 的 cache。
- Log：每個 request 一行，含 request id、token 數、排隊時間、TTFT、cache 命中。
- 版本：image tag 帶 engine commit，`/v1/models` 只列出通過驗收的模型。
- 安全：serving 路徑不執行 hub 上的遠端程式碼。Qwen4 的 tokenizer 以固定版本移植進 repo，不在 runtime 開 `trust_remote_code`。

## 11. 給 coding agent 的工作規則

這個專案最大的風險是「看起來能跑但數值是錯的」，所以規則都圍繞著可驗證性。

1. **先找 reference，不要自己推導。** 架構細節一律從 transformers 或 vLLM 的實作移植，並在 docstring 記下來源檔案與 commit。本文件第 2 節的規格表只是導覽，與 `config.json` 或 reference 程式碼衝突時，以後者為準。
2. **Reference kernel 優先。** 每個 op 先寫純 PyTorch 版並通過測試，才能寫加速版。加速版必須附等價測試。
3. **沒有驗收就沒有完成。** Milestone 的每一條驗收都要有可重跑的指令，PR 描述貼上指令與輸出。
4. **沒有 GPU 時不要假裝有。** 開發環境是 MacBook Air M4，沒有 NVIDIA GPU：用 tiny-config 在 CPU 驗證邏輯，需要 GPU 的測試標上 `@pytest.mark.gpu`。沒有實際跑過的 GPU 結果與效能數字，一律寫「未驗證」。
5. **不確定就停下來記錄。** Reference 裡找不到答案的細節（例如 QSA 的 tie-breaking、n-gram 的 hash），寫進 `docs/open-questions.md` 並回報，不要猜。
6. **不擴大範圍。** 不加非目標清單裡的功能，不為假想中的未來模型預留抽象。第 5 節的四個介面以外，能寫死就寫死。
7. **小 PR。** 一個 PR 一件事，合併前 tiny-config 與 conformance 測試全綠。每個 PR 更新 `docs/status.md`。
8. **授權。** 從其他專案複製程式碼前先確認 license，保留原始版權聲明，並記錄在 `THIRD_PARTY.md`。
9. **依賴固定版本。** torch、triton、transformers 全部 pin，升版單獨一個 PR 並重跑 golden。
10. **從 M0 開始。** 在 gap report 與 golden 存在之前，不要寫 engine 程式碼。

### 開發環境：MacBook Air M4，沒有 NVIDIA GPU

Coding agent 在 Mac 上只能驗證邏輯，所有 GPU 驗收都由 owner 執行後以報告檔交回。

**本機可以完成的工作**

- Reference kernel、model file、tiny-config 逐層 diff（對 HF reference，CPU、fp32）。
- Scheduler、CacheManager、Sampler 的邏輯與不變性測試，cache 用 CPU tensor。
- Tokenizer、chat template、parser、API conformance。

**本機不能完成的工作**

- 真實權重的 golden 與逐層 diff。不要在 Mac 上下載 27B 或 35B 的權重。
- 加速 kernel、CUDA graph、tensor parallel、效能基準。
- MPS 不作為任何驗收的依據。

**依賴分組**

- 核心依賴必須能在 macOS arm64 安裝，`import engine` 與全部 CPU 測試在 Mac 上要能跑。
- 只支援 Linux 加 NVIDIA GPU 的套件（例如 Triton、FlashAttention、FlashInfer）放進 `gpu` extra，並在 kernel registry 內延遲 import。
- 沒有 GPU 時 registry 自動只解析出 reference 實作。

**GPU 驗收：離線環境的交付流程**

GPU 環境網路隔離、沒有 git，只能把打包好的檔案送進去，所以每次往返都很貴。設計目標是送一包進去、一次跑完所有驗收、帶出一份小報告，agent 就能繼續工作。

| 包 | 內容 | 更新時機 | 大小 |
| --- | --- | --- | --- |
| 環境包 | Docker image，或 conda-pack 加 wheelhouse：Python、torch、triton、加速 kernel、transformers | `uv.lock` 改變時 | 大 |
| 程式碼包 | `git archive` 的原始碼、`VERSION` 檔（commit、dirty 旗標、sha256）、測試、`accept.sh` | 每次迭代 | MB 級 |
| 權重 | Qwen3.8-27B 約 55 GB（估算）；Qwen4 BF16 72.7 GB 加 n-gram 41 GB | 換模型時，送一次 | 數十到上百 GB |
| vLLM 對照 image | M0 baseline 與 fixture 錄製用，例如 `vllm/vllm-openai:qwen4` | vLLM 升版時 | 大 |

**一次往返的流程**

1. 外面：`make bundle` 產出 `engine-<commit>.tar.zst` 與 sha256。環境包只在依賴改變時重建。
2. 環境包在外面的 Linux x86\_64 機器或 CI 上建置，只用預編好的 wheel。不在 Mac 上用模擬去編 CUDA 套件。
3. 送進去後執行 `./accept.sh`。先做 preflight：檢查 sha256、GPU 型號與 driver、套件能否 import、權重 hash。
4. Preflight 通過後，跑到目前 milestone 為止的所有 GPU 驗收。單項失敗不中斷，全部跑完再出報告。
5. 4 張 A100 平行跑：GPU0 跑 Qwen3.8、GPU1 與 GPU2 跑 Qwen4（TP=2）、GPU3 跑 kernel 等價測試與效能。
6. 產出 `report-<commit>-<gpu>.json` 與 `report.md`，帶出來後放進 repo 的 `reports/`，agent 依報告修正。

**報告的設計要求**

- 一份報告就要能定位問題，不能靠第二趟。誤差細到 op 層級（不只是逐層），附 tensor 統計（mean、std、max abs、NaN 數）與第一個分歧 token 的位置。
- 報告是小型文字檔，內含環境資訊、每條驗收結果、每項失敗的 log 尾段。
- 報告必須引用程式碼包的 `VERSION`；對不上的報告不採用。
- 能帶出大檔時，`--dump-repro` 匯出出錯那一層的輸入與輸出。不能帶出時，agent 在 Mac 上用同 shape 的隨機權重嘗試重現。

**離線執行規則**

- 執行時設定 `HF_HUB_OFFLINE=1` 與 `TRANSFORMERS_OFFLINE=1`，不從任何網路位置下載。
- 權重、golden、tokenizer 的路徑全部由設定檔指定，不寫死。
- Golden 在環境內用 HF transformers 產生，留在環境內，不帶出。

往返成本高，所以 Mac 上的 CPU 測試要盡量強。若公司政策允許，可以用外部雲端 GPU 做日常迭代，隔離環境只跑正式驗收。

**未驗證程式碼的限制**

- 加速 kernel 的 PR 要等對應的 GPU 報告通過才能合併。
- 其他 PR 不能依賴尚未通過 GPU 驗證的 kernel。
- 每個 GPU 專屬的功能都要保留 reference 路徑，讓同一個測試在 Mac 上也能跑。

## 12. 風險與未決問題

最需要先確認的是 A100 上的實際缺口：如果 M0 發現 vLLM 在 A100 上已經能跑兩個模型，專案的優先順序要重新評估。

| 風險 | 影響 | 對策 |
| --- | --- | --- |
| QSA 的細節不在 model card 裡（block 評分、tie-breaking、未滿 block 的處理） | 輸出錯誤且不易察覺 | 從 reference 程式碼移植；長 context 的 golden 要超過 2,048 token，才會觸發 block 選擇 |
| A100 上沒有現成的 QSA 與 MoE 加速 kernel | A100 吞吐量遠低於 Hopper | 接受 reference kernel 先上線；Triton 版排在 M5 之後 |
| GDN state checkpoint 很大（Qwen3.8 每個約 75 MB，估算） | Prefix cache 吃掉大量記憶體 | Checkpoint 間隔可設定；只在 chat turn 邊界存；可放 host memory |
| MTP draft 被拒絕時要回滾 recurrent state | 實作錯誤會污染後續輸出 | M2 就先做好 snapshot 與 restore；MTP 開關的不變性測試 |
| bf16 誤差在 64 層累積 | 逐層 diff 誤報 | fp32 tiny-config 當邏輯的最終裁判 |
| 不做 guided decoding | `tool_choice` 只支援 `auto` 與 `none` | 在相容性文件明列；需要 `required` 的 request 由 gateway 送 vLLM |
| vLLM 改版很快 | 缺口消失，或 fixture 過期 | 每季重跑 M0 的 gap report 與 fixture 錄製 |
| 一個團隊維護一個 engine | 長期負擔 | 核心維持在 1 萬行內；任何時候都能切回 vLLM |

**需要 owner 回答**

- [ ] GPU 環境能跑 Docker 嗎？不能的話，環境包改用 conda-pack 或 wheelhouse 加 venv。
- [ ] Prod 流量型態：尖峰並發數、平均與最長 context。這決定 state slot 數與 KV pool 大小。
- [ ] 需要 `tool_choice: required` 或結構化輸出嗎？需要的話 guided decoding 要移進範圍。
- [ ] 需要影像或影片輸入嗎？何時需要？
- [ ] Gateway 整合測試放在哪個 repo？Coding agent 能不能執行？
- [ ] 報告怎麼帶出來？單次能帶多大的檔案？這決定 repro bundle 能不能用？

* [ ] H100 與 H200 也在同一個隔離環境嗎？還是隔離環境只有 A100？
* [ ] 模型權重已經在環境內，還是要一併送進去？
* [ ] 外面有沒有 Linux x86\_64 機器或 CI 可以建環境包？
* [ ] 公司允許用外部雲端 GPU 做日常迭代嗎？

**需要從 reference 查證**

- [ ] GDN state 的實際 shape 與 dtype（本文件的 75 MB 與 31 MB 是估算）。
- [ ] N-gram embedding 的 hash 方式，以及 layer 2 的 gated projection 與 convolution。
- [ ] Qwen4 是否有 Position Learning Enhancement（vLLM Ascend 教學有提到，model card 沒有）。
- [ ] Qwen3.8-27B 的 `config.json` model\_type 與 MTP 層數。
- [ ] FlashAttention 與 FlashInfer 在 SM80 上實際支援的 op。

## 13. 參考資料

規格與數字的來源（2026-12-08 讀取）：

- [Qwen/Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Qwen/Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Qwen/Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)：Qwen4 架構的預覽版，指向技術報告
- [vLLM：Qwen4-35B-A3B day-0 support](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- [vLLM recipe：Qwen4-35B-A3B](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
- [vLLM recipe：Qwen3.8-27B](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)
- [Raschka LLM architecture gallery：Qwen4-35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/)
- [Raschka LLM architecture gallery：Qwen3.8-27B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-27b/)

實作時要讀的程式碼與文件（本計畫撰寫時未逐頁查證，使用前確認內容與 license）：

- [QwenLM/Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next)：技術報告，QSA、gated residual、n-gram embedding 的細節
- [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)：約 1,200 行的 vLLM 精簡實作，engine loop 與 scheduler 的結構參考
- [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)：Gated DeltaNet 與 sparse attention 的 Triton kernel
- [vLLM Ascend：Qwen4-35B-A3B 教學](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen4-35B-A3B.html)：提到 PLE 與 QSA operator
- vLLM 與 transformers repo 中 `qwen4_moe` 與 `qwen3_5` 的 model 檔：逐層實作的 reference
