# 未決問題與已查證的事實

規則：reference 裡找不到答案的細節記在這裡，不要猜（[AGENTS.md](../AGENTS.md) 第 5 條）。查到答案後移到「已查證」，並寫下來源。

最後更新：2026-12-09

## 已查證

來源的讀取日期都是 2026-12-09。「transformers」指 PyPI 的 `transformers==5.27.0`。

### 計畫第 12 節「需要從 reference 查證」的項目

| 問題 | 答案 | 來源 |
| --- | --- | --- |
| Qwen3.8-27B 的 `model_type` | 頂層是 `qwen3_5`，`text_config` 是 `qwen3_5_text`。`architectures` 是 `Qwen3_5ForConditionalGeneration` | Hugging Face `Qwen/Qwen3.8-27B` 的 `config.json` |
| Qwen3.8-27B 的 MTP 層數 | `mtp_num_hidden_layers: 1` | 同上 |
| Qwen4 有沒有 Position Learning Enhancement | 沒有這個東西。config 裡的 `ple_*` 是 Per-Layer Embedding，也就是 n-gram embedding 本身。`ple_layer_ids: [2]` 是從 1 開始數的層號 | transformers `models/qwen4_moe/configuration_qwen4_moe.py` 的 docstring |
| N-gram embedding 的 hash 方式 | 實作在 `Qwen4MoeTextNGramEmbedding`：每個 head 的詞表大小是 `ngram_vocab_size_base` 之後的質數，乘數由 `_splitmix64` 從 `seed` 推出來。head 數是 `(ngram_size − 1) × heads_per_ngram` = 16，每個 head 的維度是 `ple_embed_dim ÷ 16` = 128。細節 M5 再移植 | transformers `models/qwen4_moe/modeling_qwen4_moe.py` |
| Layer 2 的 gated projection 與 convolution | 實作在 `Qwen4MoeTextPLELayer`，有一個 dilated depthwise convolution，kernel 大小是 `ple_conv_kernel_size` = 4。細節 M5 再移植 | 同上 |

還沒查的兩項留在下面的「未決」。

### 寫 M0 腳本時查到的

| 事實 | 來源 |
| --- | --- |
| transformers 5.27.0 同時有 `qwen3_5` 與 `qwen4_moe` 的實作，`AutoModelForCausalLM` 可以從 `*ForConditionalGeneration` 的 checkpoint 載入純文字部分，logits 和完整類別相同 | 本 repo 的 `tests/tiny/test_golden.py` |
| Qwen3.8 的 `config.json` 有 `attn_output_gate`、`output_gate_type: "swish"`，但 transformers 的 `qwen3_5` 實作不讀這兩個 key：attention 的 gate 固定是 sigmoid，GDN 的 gated norm 固定是 silu（就是 swish）。行為和 config 一致，只是寫死的 | transformers `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5Attention`、`Qwen3_5RMSNormGated` |
| Qwen4 的 `output_gate_type: "sigmoid"` 有被讀取，用在 GDN 的 gated norm | transformers `models/qwen4_moe/modeling_qwen4_moe.py` |
| Qwen4 的 checkpoint 在 `layer_types` 寫 `full_attention`，實際上是帶 indexer 的 `indexed_attention`（QSA）。config 類別載入時會改寫 | transformers `models/qwen4_moe/configuration_qwen4_moe.py` |
| 計畫說的 gated residual 在程式碼裡叫 hyper-connection：`hc_count` = 4 條 residual stream，每層的輸入輸出寬度是 4 × `hidden_size`。Qwen4 沒有 final norm，`lm_head` 之前是 `hyper_connection_mixer` | transformers `Qwen4MoeTextGatedResidual`、`Qwen4MoeTextModel` |
| Qwen4 有三種 conv state：GDN 的 convolution、PLE 的 convolution、n-gram context | transformers `Qwen4MoeTextConfig.__post_init__` 的 `number_of_conv_states` |
| transformers 有三個來源會把 GDN、causal conv、RMSNorm 等換成加速 kernel，優先順序是 Hub kernels、原套件（`fla`、`causal_conv1d`）、純 PyTorch。其中 Hub kernels 預設是開的：`from_pretrained` 沒有傳 `use_kernels` 時會設成 True，環境變數 `USE_HUB_KERNELS=NO` 可以關掉。`kernels` 套件是 transformers 的硬性依賴 | transformers `modeling_utils.py` 的 `from_pretrained`、`integrations/hub_kernels.py` 的 `use_kernel_func_from_hub_with_fallback` |
| `generate()` 會把模型 `generation_config.json` 裡沒被明確指定的欄位補進傳入的設定。兩個模型的 `generation_config.json` 目前只有 `do_sample`、`temperature`、`top_k`、`top_p` 與 token id，不影響 greedy | transformers `generation/utils.py`；Hugging Face 上兩個模型的 `generation_config.json` |
| transformers 回傳的 `hidden_states` 最後一個元素是 `lm_head` 的輸入，不是最後一層的原始輸出。Qwen4 的第一個元素是 embedding 複製成 4 條 stream 之後的值 | 本 repo 的 `tests/tiny/test_golden.py` |
| Qwen4 的 tokenizer 需要 `tiktoken` 與 `trust_remote_code=True`。`tokenizer-compat/` 是一般的 HF tokenizer，只供相容，產生的 token id 可能不同。把 render 好的字串再 tokenize 一次得不到正確的 id，所以要用 `apply_chat_template(..., tokenize=True)` | `Qwen/Qwen4-35B-A3B` 的 `README-tokenizer.md` |
| vLLM 的 Qwen4 recipe 要求 vLLM >= 0.36.0（撰寫時還沒正式釋出，用 nightly），image 是 `vllm/vllm-openai:qwen4`。Qwen3.8 的 recipe 要求 vLLM >= 0.17.0 與 transformers >= 5.8.0，image 是 `vllm/vllm-openai:qwen38` | `recipes.vllm.ai` 的兩頁 |
| vLLM 的文章與兩份 recipe 都沒有提到 A100、Ampere 或 SM80 | 同上，以及 `vllm.ai/blog/2026-12-04-qwen4-35b-a3b` |

### 寫 M1 時查到的

| 事實 | 來源 |
| --- | --- |
| **GDN state 的實際大小（Qwen3.8-27B）**：48 個 GDN 層，每層 recurrent state `[48, 128, 128]`（value head 48、key head 16，各 128 維），dtype 是 fp32，3 MiB；conv state `[10240, 3]`，模型 dtype，bf16 時 60 KiB。每條 sequence 合計 **146.8 MiB**，比計畫第 3 節估的 75 MB 大一倍（估算大概是用 bf16 算的）。計畫裡「32 個 state slot 約 2.4 GB」要改成約 4.6 GiB，KV 的空間相應變少。KV cache 是每 token 64 KiB（16 個 attention 層 × K、V × 4 個 KV head × 256 維 × bf16） | Hugging Face `Qwen/Qwen3.8-27B` 的 `config.json`；transformers `Qwen3_5GatedDeltaNet` 與 `torch_chunk_gated_delta_rule`（state 在 fp32 計算與保存）；config 的 `mamba_ssm_dtype: "float32"` |
| Qwen3.5-0.8B 和 Qwen3.8-27B 是同一個架構（`model_type: qwen3_5`），差在維度：24 層、hidden 1024、GDN 的 key/value head 都是 16（沒有分組）、`tie_word_embeddings: true`。它的 repo 沒有 `generation_config.json`，eos 只有 config 裡的 248044 | Hugging Face `Qwen/Qwen3.5-0.8B` 的 `config.json` 與檔案清單 |
| 純文字輸入時，interleaved mrope 等於一般的一維 RoPE：T、H、W 三組 position id 相同，`recomposition_frequencies` 交錯拼回去的結果不變 | transformers `Qwen3_5TextRotaryEmbedding`；本 repo `tests/unit/test_kernels.py::test_rope_matches_hf_interleaved_mrope_for_text`（逐位元相同） |
| HF 的 causal conv1d 參考實作（`F.conv1d(groups=C)`）在 CPU 上被拆成 C 次小卷積，Qwen3.5-0.8B 每個 decode token 約 1 秒，產生 golden 很慢。engine 的 reference 改用 unfold 加乘加，數學相同 | 2026-12-09 在 MacBook Air M4 上用 `torch.profiler` 量到 `aten::_slow_conv2d_forward` 佔 68% |


## 未決

### 需要 owner 回答

已經回答的：

- [x] GPU 環境能跑 Docker 嗎？**可以**（owner，2026-12-09）。所以 vLLM 用 `docker run` 啟動，環境包做成 Docker image，驗收用 `run-in-env.sh` 在環境包的容器裡執行。
- [x] GPU 環境的 NVIDIA driver 夠不夠新？**driver 支援 CUDA 13 以上**（owner，2026-12-09）。`torch==2.15.0` 的 Linux wheel 是 CUDA 13.2 版，可以直接用。實際的 driver 版本號沒有記錄，第一份報告的 `preflight.gpu` 會帶出來。

還沒有答案、會影響 M0 執行的：

- [ ] **驗收的容器可以掛 `/var/run/docker.sock` 嗎？** `run-in-env.sh` 需要它，驗收流程才能從容器裡啟動與關閉 vLLM 的容器。這等於讓該容器能控制主機的 Docker。不允許的話，要改成在主機上直接用 Python 執行 `accept.sh`，那就需要主機上有 Python 3.12 與全部套件。這題是決定用 Docker 之後新出現的。
- [ ] **GPU 環境的 Docker 有裝 NVIDIA container toolkit 嗎？** `docker run --gpus` 需要它。vLLM 的官方指令也用 `--gpus`，所以大概有，但沒有確認。
- [ ] **GPU 主機有沒有下面任何一種情況？** 有的話 `run-in-env.sh` 第一次執行就會失敗，要先調整。這些是審查時列出的，都是依對 Docker 的了解推論，沒有實測：
  - SELinux 是 enforcing，而且 Docker 開了 SELinux 支援（或 `docker` 其實是 podman）：掛載的目錄與 `docker.sock` 會被拒絕存取。解法是兩個 `docker run` 都加 `--security-opt label=disable`。
  - 程式碼包、`work_dir` 或權重放在開了 root_squash 的 NFS 上：容器裡的 root 寫不進去。
  - rootless Docker 或 userns-remap：`/var/run/docker.sock` 不存在，或容器裡沒有權限用它。socket 在別的位置時可以用 `DOCKER_SOCK` 指定。
  - GPU 被設成 EXCLUSIVE_PROCESS 模式：驗收的容器與 vLLM 的容器都帶 `--gpus`，可能互相擋到。
- [ ] 模型權重已經在環境內，還是要一併送進去？vLLM 的 recipe 用的是 FP8 checkpoint（`Qwen/Qwen4-35B-A3B-FP8`），這個也要有。
- [ ] 外面有沒有 Linux x86_64 機器或 CI 可以建環境包？
- [ ] H100 與 H200 也在同一個隔離環境嗎？
- [ ] 報告怎麼帶出來？單次能帶多大的檔案？目前一趟帶出來的東西是數百 KB 的文字檔。

### 需要從 reference 查證

- [ ] FlashAttention 與 FlashInfer 在 SM80 上實際支援的 op。要在 A100 上實測。

### M0 的設計決定，需要確認

- [x] **「最終 logits」存多少。** Golden 存最後一個位置的完整 logits 加上每個位置的 top-20。M1 的 `tools/layerdiff` 用這些就夠了（比每個位置的 top-1 與最後位置 logits 的相對誤差），不需要完整的 `[T, vocab]`。
- [ ] **長 prompt 只存部分位置。** 超過 4,096 token 的 prompt 只存前 2,048 與後 2,048 個位置的 hidden state。
- [ ] **A100 上要試哪些 vLLM 組合。** `configs/m0.a100.example.toml` 裡有兩個非 recipe 的組合，旗標是我從 recipe 的指令推出來的，沒有驗證過。
- [ ] **兩個模型用不同的 vLLM image。** 計畫說「用同樣的 vLLM image 跑兩個模型」，但官方 recipe 給的是兩個 image（`qwen38` 與 `qwen4`）。設定檔範例照 recipe 寫。要不要改成都用 `qwen4` 由 owner 決定。

### 會影響 M3 與 M4

- [ ] **Runtime 要不要保留 transformers。** M1 的 frontend 直接用 transformers 的 tokenizer 與 `apply_chat_template`，保證 token id 和 golden 相同（HF 的 chat template 還會處理使用者文字裡的控制 token，自己重寫容易出錯）。代價是 serving 的 process 要 import transformers。M3 寫 server 時決定要不要換掉。Qwen4 的 tokenizer 需要 `trust_remote_code`，和計畫第 10 節「serving 不執行 hub 的程式碼」衝突，M5 前要有解法。

- [ ] **Bench 用了兩個不在計畫第 9 節的東西**：`/v1/completions` 的 token id 陣列 prompt，以及 vLLM 的擴充欄位 `ignore_eos`。本引擎要和 vLLM 用同一組 request 比效能的話，M3 要支援這兩樣，或者 bench 要換做法。vLLM 接不接受這兩樣，fixture 的 `completions_token_ids` 與 `completions_ignore_eos` 會錄到。
- [ ] **Qwen4 怎麼關 thinking。** Model card 說在 `chat_template_kwargs` 設 `reasoning_effort: "off"`；vLLM 的 recipe 說在 request 頂層設 `reasoning_effort`，而且關閉要用 `"none"`，不是 `"off"`。兩種寫法 fixture 都會錄。
- [ ] **Reasoning 的欄位名稱。** Model card 的範例讀的是 `delta.reasoning_content`。vLLM 實際回的欄位名稱以 fixture 為準。歷史訊息裡要用哪個欄位名把 reasoning 傳回去也不確定，所以 `preserve_thinking` 錄了 `reasoning_content` 與 `reasoning` 兩種寫法，比較兩筆的 `usage.prompt_tokens` 就知道 server 認哪一個。
- [ ] **Bench 不帶 `seed`。** 我記得 vLLM 對帶 seed 的 request 要逐筆取樣，高並發時會變慢，baseline 會被壓低，所以 bench 的 request 不帶 seed。這個行為沒有查證；代價是同一組 request 每次生成的內容不同。輸入的 prompt 仍然是固定的。
- [ ] **輸出是空字串的 chunk 怎麼算。** Bench 把每個帶 `choices` 的 chunk 都算成一次輸出，不管 `text` 是不是空的，因為隨機輸入加 `ignore_eos` 時模型常吐特殊 token。vLLM 實際上會不會送空字串的 chunk 沒有查證；結果裡的 `empty_text_chunks` 會顯示有多少。
- [ ] **vLLM 對不支援的欄位怎麼回。** 計畫要求本引擎回 400。vLLM 的行為由 fixture 的 `err_unknown_field` 決定；兩者不同的話，gateway 整合測試可能會踩到。
- [ ] **Baseline 的數字不能和 vLLM 文章比。** 文章沒有寫 benchmark 工具、request 數與資料集，所以 `tools/bench/workloads.py` 的定義是本專案自己訂的。
- [ ] **bf16 的 greedy 可能本來就不穩。** Tiny-config 的 Qwen4 在 bf16 下，HF 自己的兩條路徑（帶 cache 的逐步解碼與整段 forward）有一個 token 不一致，那一步的 top-1 與 top-2 logit 完全相同。隨機權重的 logits 很平，真實權重應該好很多，但「greedy 256 token 完全一致」這條標準在 bf16 上需要看真實數字。Golden 會記錄每個 prompt 的最小 margin。
