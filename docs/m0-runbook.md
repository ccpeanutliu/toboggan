# M0 執行手冊：把基準與缺口實測送進 GPU 環境

M0 不寫 engine 程式碼，只拿事實：vLLM 在 A100 與 H100 上實際能跑什麼、跑多快，以及 HF transformers 的 reference 輸出。腳本已經寫好，這份手冊說明 owner 怎麼執行。

這份流程在 Mac 上用 tiny-config 模型與假 server 整條跑過（打包、解開、`./accept.sh`、產生報告）。環境包的 Docker image 與「在容器裡跑驗收」這一段另外在 Mac 的 Docker Desktop 上對真的 Docker 跑過，包含中止的各種情況（細節在 [devlog](devlog/2026-12-09-env-image.md)）。**在真實 GPU 環境還沒有跑過**：GPU、真的 Linux 主機、真的 vLLM image 這三樣都還沒有驗證到。

目前優先驗收 Qwen3.8-27B。下方 Qwen4 範例保留供查閱，現行模型與驗收門檻見[現行目標](CONTEXT.md)。

## 一趟往返會產生什麼

| 產出 | 位置 | 帶出來嗎 |
| --- | --- | --- |
| 驗收報告 `report-<commit>-<gpu>-<開始時間>-<run_id>.json` 與 `.md` | `reports/` | 帶出 |
| Golden 摘要 `golden-summary-<model>-<dtype>-<run_id>.json` | `reports/` | 帶出 |
| 相容性 fixture `fixtures-<啟動組合>-<run_id>.tar.gz` | `reports/` | 帶出 |
| Golden 本體（每層 hidden state 等） | `<work_dir>/golden/` | 留在環境內 |
| vLLM 與 golden 的完整 log | `<work_dir>/logs/` | 留在環境內；失敗項目的 log 尾段已經在報告裡 |

帶出來的檔案都是小型文字檔。Mac 上的試跑裡，一個模型的報告加摘要加 fixture 約 170 KB；真實模型的摘要會大一些，因為層數多。

## 1. 送進去之前要準備的東西

| 包 | 內容 | 什麼時候要重送 |
| --- | --- | --- |
| 程式碼包 | `make bundle` 產生的 `dist/engine-<commit>.tar.zst` 與 `.sha256` | 每次迭代 |
| 環境包 | `make env-image` 產生的 Docker image：Python 3.12、`uv.lock` 裡的套件、docker CLI | `uv.lock` 改變時 |
| 權重 | `Qwen/Qwen3.8-27B`（約 55.6 GB）、`Qwen/Qwen4-35B-A3B`（約 114 GB，含 n-gram 表）、`Qwen/Qwen4-35B-A3B-FP8` | 換模型時 |
| vLLM image | `vllm/vllm-openai:qwen38`、`vllm/vllm-openai:qwen4` | vLLM 升版時 |

權重大小是 2026-12-09 在 Hugging Face 頁面上看到的數字。FP8 那個 repo 的大小沒有查。

### 環境包

環境包是一個 Docker image：Python 3.12、`uv.lock` 裡的套件、docker CLI。它不含程式碼，程式碼包在執行時掛進去，所以只有 `uv.lock` 改變時才需要重建。Image 的 tag 是 `uv.lock` 的 sha256 前 12 碼，preflight 會確認容器裡的環境和程式碼包的 `uv.lock` 是同一份。

在外面的 Linux x86_64 機器上建（計畫的要求；只安裝預編好的 wheel，不編譯）：

```bash
make env-image
```

產出是 `dist/llm-engine-env-<lock>-amd64.tar.zst` 與 `.sha256`。image 裡有 CUDA 版的 torch，檔案會有好幾 GB。GPU 環境沒有 `zstd` 的話改用 gzip：

```bash
COMPRESS=gz make env-image
```

送進 GPU 環境後先驗證再載入：

```bash
sha256sum -c llm-engine-env-<lock>-amd64.tar.zst.sha256
```

```bash
zstd -dc llm-engine-env-<lock>-amd64.tar.zst | docker load
```

gzip 版可以直接載入：

```bash
docker load -i llm-engine-env-<lock>-amd64.tar.gz
```

這個 image 在 2026-12-09 實際建過 linux/amd64 與 linux/arm64 兩個版本（在 ARM 的 Mac 上，amd64 靠模擬）：三個基底 image 的 tag 都存在，`uv sync --frozen` 裝得起來，複製進來的 docker 執行檔跑得動。Dockerfile 的最後一步會 import 全部套件並執行 `docker --version`，這幾件事之後如果壞了，`make env-image` 會在建置時就失敗。Image 約 6 GB，存檔約 2.8 GB。

還沒有驗證的是這個 image 在真的 x86_64 機器與 GPU 上執行。

Driver：owner 在 2026-12-09 確認 GPU 環境的 driver 支援 CUDA 13 以上。`torch==2.15.0` 的 Linux wheel 是 CUDA 13.2 版，所以不需要改 wheel 來源。Preflight 仍然會檢查 `torch.cuda.is_available()`。

### vLLM image

在外面有網路的機器上拉下來、存檔，送進去後載入：

要指定平台。在 ARM 的機器（例如 M 系列 Mac）上不指定的話可能拉到 arm64 版；那個版本在 GPU 環境裡載入得了、preflight 也會通過，但啟動會失敗，而且會被記成 vLLM 的缺口。

```bash
docker pull --platform linux/amd64 vllm/vllm-openai:qwen38
```

```bash
docker pull --platform linux/amd64 vllm/vllm-openai:qwen4
```

```bash
set -o pipefail; docker save vllm/vllm-openai:qwen38 | zstd -T0 -o vllm-openai-qwen38.tar.zst
```

```bash
set -o pipefail; docker save vllm/vllm-openai:qwen4 | zstd -T0 -o vllm-openai-qwen4.tar.zst
```

`set -o pipefail` 是為了讓 `docker save` 失敗時整行失敗，不然 `zstd` 會把空輸入壓成一個看起來正常的小檔案。存完看一下檔案大小，應該是好幾 GB。GPU 環境裡兩個都要載入：

```bash
zstd -dc vllm-openai-qwen38.tar.zst | docker load
```

```bash
zstd -dc vllm-openai-qwen4.tar.zst | docker load
```

設定檔範例的 `docker run` 帶了 `--pull=never`，而且 preflight 會先確認每個 `[[servers]]` 的 `image` 已經在本機。這是為了不讓「image 沒有載入」被記成「vLLM 在這張 GPU 上跑不起來」。

## 2. 打包程式碼

先 commit，再打包。工作目錄有未 commit 的修改時 `make bundle` 會拒絕，因為報告要能對應到一個確定的 commit。

```bash
make bundle
```

GPU 環境沒有 `zstd` 的話改用：

```bash
make bundle-gz
```

## 3. 在 GPU 環境裡執行

確認檔案沒壞，然後解開：

```bash
sha256sum -c engine-<commit>.tar.zst.sha256
```

```bash
zstd -dc engine-<commit>.tar.zst | tar -xf - && cd engine-<commit>
```

不用 `tar --zstd`，因為它需要 GNU tar 1.31 以上，RHEL 8 與 CentOS 7 內建的版本比這個舊。用 `make bundle-gz` 打的包則是 `tar -xzf engine-<commit>.tar.gz`。

複製設定檔範例，把路徑改成環境裡的實際位置。設定檔要放在程式碼包裡（`configs/` 底下），容器裡才讀得到；放在外面的話 `run-in-env.sh` 會直接拒絕。

```bash
cp configs/m0.a100.example.toml configs/m0.a100.toml
```

要改的地方：

- `[run] work_dir`：放 golden 與 log 的目錄。預留約 60 GB（估算，見下面「Golden 的磁碟用量」）。
- `[models.*] path`：權重目錄。
- `[[servers]] cmd`：vLLM 的 `docker run` 指令。裡面的 `-v /models:/models:ro` 與 GPU 編號要對上實際環境。`-v` 寫的是主機路徑。
- 權重目錄裡的檔案如果是指向別處的 symlink（例如 Hugging Face cache 的結構），把實際存放的目錄加進 `[run] extra_mounts`，否則容器裡讀不到。

執行。一趟要跑好幾個小時，建議在 `tmux` 或 `screen` 裡執行，才看得到完整的輸出：

```bash
./run-in-env.sh --config configs/m0.a100.toml
```

H100 用另一份設定：

```bash
./run-in-env.sh --config configs/m0.h100.toml
```

`run-in-env.sh` 在主機上執行，它會：

1. 找到 tag 和這個程式碼包的 `uv.lock` 對應的環境包 image；找不到就停下來，並告訴你要載入哪一個。
2. 讀設定檔，把權重（唯讀）與 `work_dir`（可寫）以「主機路徑 = 容器內路徑」掛進容器。兩邊路徑必須相同，因為 vLLM 是由主機的 Docker 啟動的，設定檔裡 vLLM 的 `-v` 寫的是主機路徑。
3. 在容器裡執行 `./accept.sh`，帶 `--gpus all`、`--network host`，並掛上 `/var/run/docker.sock`。

**掛 `/var/run/docker.sock` 等於讓這個容器能控制主機的 Docker。** 這是必要的：驗收流程要自己啟動與關閉 vLLM 的容器。如果 GPU 環境的政策不允許，見下面「不經過環境包容器」。

`--config` 的相對路徑是相對於程式碼包的根目錄。容器裡是 root，結束時會把報告目錄的擁有者改回執行 `run-in-env.sh` 的使用者，帶出時不用 sudo。`work_dir` 裡的 golden 與 log 則會是 root 的。

啟動前 `run-in-env.sh` 會先檢查幾件事，任何一項不成立就停下來並說明原因：連不連得到 Docker、環境包載入了沒、有沒有同名的驗收容器、有沒有上一趟留下來還在跑的 `m0-*` 容器（它們會佔著 port 與 GPU）、設定檔列的路徑存不存在。

終端機或 SSH 連線斷掉**不會**中止驗收。容器裡的 accept 會忽略 SIGHUP，驗收的容器繼續跑（實測過：連 docker CLI 被強制終止，容器都還在）。連線斷掉後改用這個看輸出，報告照樣寫在 `reports/`：

```bash
docker logs -f llm-engine-accept
```

要中止執行中的驗收，在原本的視窗按 Ctrl-C，或在別的視窗：

```bash
docker stop -t 300 llm-engine-accept
```

它需要時間關掉 vLLM 並寫出部分報告。不加 `-t` 的話，Docker 等 10 秒就會強制終止，vLLM 的容器可能留下來。

### 不經過環境包容器

主機上本來就有 Python 3.12 與 `uv.lock` 裡的套件時，可以直接執行 `accept.sh`，vLLM 照樣用 `docker run` 啟動：

```bash
PYTHON=/path/to/env/bin/python ./accept.sh --config configs/m0.a100.toml
```

這時 `preflight.env` 會是略過（無法確認套件版本和 `uv.lock` 一致）。

### 執行順序

1. **Preflight**：程式碼包的雜湊、環境包和 `uv.lock` 是否一致、GPU 型號與 driver、套件能否 import、離線環境變數、連不連得到 Docker 與 vLLM 的 image 是否已載入、權重是否存在與 sha256。任何一項失敗，後面全部略過。
2. **每個 vLLM 啟動組合**，依設定檔的順序一個一個來：確認 port 沒有人在聽 → 啟動 → 等 `/health` → smoke request → baseline bench → 錄 fixture → 關閉並確認 port 已經釋放。啟動失敗時記下 returncode 與 log 裡的錯誤行，然後換下一個組合。在 A100 上這正是要量的東西。
   - port 上已經有 server 時這個組合會直接失敗，不會去量它。這是為了避免把前一個組合留下來的 server 的數字記到這個組合名下。
3. **Golden**：每個模型、每個 dtype 各開一個 process 跑。

單項失敗不會中斷。每完成一項就會更新報告的 `.json`，所以中途被終止（包含 `kill` 與 SSH 斷線）也會留下到那時為止的結果，報告裡 `partial` 會是 `true`；自己啟動的 server 也會被關掉。全部跑完才會產生 `.md`。有失敗項目時 `accept.sh` 的 exit code 是 1，被中斷是 130。

GPU 探測會列出 driver 所見裝置，另按 PyTorch 的 CUDA 編號逐一配置、加一並讀回。兩種編號可能不同。無法驗證任一可見裝置時，`require_gpu = true` 會失敗，選填時會略過並留下原因。探測通過只代表簡單運算成功，模型與效能仍需另外驗收。

啟用 `hash_weights` 時，每輪 preflight 都重新讀取分片。只要指定 `expected_sha256_file` 就會比對，即使關掉一般雜湊紀錄也一樣。Golden 每個 dtype 另讀一次權重，請把這段 I/O 算進執行時間。驗收期間保持模型目錄唯讀，同一個 work_dir 避免同時跑多輪，共用的 golden 本體與 log 會更新。

打本機 server 的 request 一律不走 proxy，環境裡有設 `http_proxy` 也不受影響。

### 只重跑一部分

```bash
./run-in-env.sh --config configs/m0.a100.toml --only golden
```

```bash
./run-in-env.sh --config configs/m0.a100.toml --only server.vllm-qwen4-bf16-tp2-plain
```

```bash
./run-in-env.sh --config configs/m0.a100.toml --skip golden.qwen4_35b_a3b.fp32
```

也可以選到單一步驟，server 會照樣啟動，只是其他步驟略過：

```bash
./run-in-env.sh --config configs/m0.a100.toml --only server.vllm-qwen38-bf16-tp1.bench
```

每次執行都會產生一份新的報告，檔名帶開始時間與隨機 run_id。同一次執行的進度、最終報告、fixture 封存檔與 golden 摘要共用 run_id。`make gap-report` 會把 `reports/` 裡的每一份都列出來。Preflight 每次都會跑。

Golden 重跑時會沿用已經完成的 prompt，但只在「指紋」相同時才沿用：golden 工具的原始碼、模型的 `config.json`、safetensors 分片與索引的 SHA-256、dtype、產生與擷取選項、裝置設定和實際分配、套件版本，任何一項變了就重算。資料檔的雜湊對不上（例如上次寫到一半被終止）也會重算。要無條件全部重算：

```bash
./run-in-env.sh --config configs/m0.a100.toml --only golden --no-resume
```

## 4. 帶出來之後

把報告和對應檔案放進 repo 的 `reports/`。只匯入完整報告內標為 pass 的 fixture，先對照同一步驟的 `archive_sha256`。下例的三個變數取自同一份報告。

```bash
archive="reports/fixtures-${server:?}-${run_id:?}.tar.gz"
dest="tests/conformance/fixtures/$run_id"
printf '%s  %s\n' "${archive_sha256:?}" "$archive" | shasum -a 256 -c - &&
  mkdir -p "$dest" && tar -xzf "$archive" -C "$dest"
```

錄製失敗也保留封存檔供診斷。查 `index.json` 的 `invalid` 和 `diagnostics`，修正後重錄。預期成功的串流需收到每個 choice 的正常 finish_reason 和完整的 `[DONE]`。預期錯誤的 request 接受 4xx，探索案例接受 2xx 或 4xx。正式比對會拒絕已標記無效、空白或缺件的錄製。

Gap report 列出各輪範圍、失敗步驟與錯誤摘要。只有已結束的報告中，該組 bench 所有並發級別均有請求、全數成功且輸出吞吐有效，才會列入基準表。仍須核對硬體與 workload 才能做效能比較。

產生 gap report：

```bash
make gap-report
```

然後 commit。報告裡的 `version.commit` 要和 repo 裡的某個 commit 對得上，對不上的報告不採用。

## A100 設定檔裡的啟動組合

| 組合 | 來源 | 預期 |
| --- | --- | --- |
| `vllm-qwen38-bf16-tp1` | 官方 recipe 的預設指令 | 不確定。recipe 沒有提 A100 |
| `vllm-qwen4-fp8-recipe` | 官方 recipe 原樣（FP8 權重、NVFP4 KV、MTP） | 預期失敗：文章說 NVFP4 KV 需要 SM89 以上，A100 是 SM80 |
| `vllm-qwen4-bf16-tp2-plain` | 本專案加的：BF16、TP=2、預設 KV dtype、不開 MTP | 不確定。這是 A100 上最保守的組合 |
| `vllm-qwen4-bf16-tp2-mtp` | 本專案加的：上一個加上 MTP | 不確定 |

後兩個組合的旗標是從 recipe 的指令拿掉 Hopper 專屬的部分得來的，沒有在任何 GPU 上驗證過。如果你知道其他值得試的組合，直接在設定檔加 `[[servers]]`。

## Baseline 的 workload

定義在 `tools/bench/workloads.py`，對應計畫第 8 節：

| 名稱 | 輸入 / 輸出 token | 並發 | 每個並發數的 request 數 |
| --- | --- | --- | --- |
| `rollout_512_2048` | 512 / 2,048 | 1、32、64 | 8、128、256 |
| `uncached_8k_1k` | 8,192 / 1,024 | 1、32 | 8、128 |
| `long_100k_1k` | 100,000 / 1,024 | 1 | 4 |

輸入是隨機 token id，每個 request 不同，所以不會命中 prefix cache。vLLM 的 Qwen4 文章用了同樣的輸入輸出長度與並發數，但沒有寫工具、request 數與資料集，所以這裡的數字**不能**直接和文章的數字比；它的用途是之後和本引擎在同一台機器、同一組 request 上比。

### 如何讀取 benchmark 數字

`tools.bench` 的 schema 2 使用單一 choice 的 `/v1/completions` 串流。每個事件一行 data，空行分隔。成功需要 HTTP 200、SSE、正常的 stop 或 length、正確的最終 usage 和完整的 `[DONE]`。結尾仍讀到 EOF，避免漏掉尾段錯誤。輸出 token 必須大於零且不超過 max_tokens，開啟 ignore_eos 時還要符合指定長度。預熱失敗會保留診斷，該組不列入基準。

| 欄位 | 解讀方式 |
| --- | --- |
| `ttft_ms` | 送出請求到收到首個 choice，可為空文字。沿用舊欄位名，這是用戶端估計值，伺服器生成第一個 token 的時間仍需另外量測 |
| `first_text_ms` | 到首段非空文字的時間。全程空文字仍可計入吞吐，此欄無樣本 |
| `tpot_ms` | 首末 choice 的抵達時間差除以 usage 的輸出 token 數減一。至少兩個 token、兩個 choice 且時間跨度大於零才採用。合併傳輸與緩衝會影響估計 |
| `e2e_ms` | 到完整 DONE 的時間，不含其後等待 EOF。吞吐量仍按整輪牆鐘時間計算 |

樣本數見 `first_text_samples` 和 `tpot_samples`。破折號代表沒有可用量測。相同網路讀取中的事件使用同一時間戳。舊版報告可供查閱，缺少串流驗證證據，正式比較請用相同新版 client 重跑兩端。

## Golden 的內容

每個（模型、dtype）組合對 20 個固定 prompt 各存一個 safetensors 檔：

- `embed`、每一層的輸出 `layer.NNN`、`final`（`lm_head` 的輸入）。
- 256 token 以內的 prompt 另外存每層子模組的輸出（`module.model.layers.N.<name>`），之後逐層 diff 才能細到 op 層級。
- 最後一個位置的完整 logits，以及每個位置的 top-20。
- Greedy decode 的前 256 個 token。
- `manifest.json`：每個 tensor 的 mean、std、max abs、NaN 與 Inf 數。

用的是純 PyTorch 路徑。transformers 預設會在 CUDA 上改用加速 kernel，來源有三個：Hub 上的 kernel（`from_pretrained` 的 `use_kernels` 預設是開的）、`fla` 套件、`causal_conv1d` 套件。Golden 工具把三個都關掉，manifest 會記錄關掉之後的狀態；載入後 `use_kernels` 仍然是開的話會直接中止。

### Golden 的磁碟用量（估算）

還沒有用真實 tokenizer 量過 prompt 長度，以下是用「短 prompt 合計約 2,000 token、兩個長 prompt 存約 7,000 個位置」估的：

| 模型 | fp32 | bf16 |
| --- | --- | --- |
| Qwen3.8-27B | 約 18 GB | 約 9 GB |
| Qwen4-35B-A3B | 約 14 GB | 約 7 GB |

磁碟不夠時，調小設定檔 `[models.*.golden]` 的 `max_saved_positions`（預設 4096）或 `module_max_tokens`（預設 256）。

### fp32 的 golden 可能放不下

fp32 的 Qwen3.8-27B 約 108 GB，要跨兩張以上的 A100。fp32 的 Qwen4 連 n-gram 表超過 200 GB，四張 A100 共 320 GB，放不放得下沒有把握；n-gram 表在第 2 層裡，而 decoder layer 不能拆到兩張卡上。

`device_map = "auto"` 在 GPU 放不下時不會報錯，而是把放不下的部分放到 CPU，跑起來極慢。Golden 工具偵測到這種情況會直接中止這一項並記在報告裡，bf16 的 golden 不受影響。真的要用 CPU 跑的話，在設定檔的 `[models.*.golden]` 加 `allow_cpu_offload = true`。
