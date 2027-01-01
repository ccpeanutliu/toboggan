# 在單張 A100 80 GB 驗證 Muse Glimmer 1.5 30B 並開啟 API

適用於 Linux、Bash、Python 3.12，已經有專案的 `.venv`、`uv` 和本機 BF16 權重。更新程式後可以全程離線操作。先做第 1 至 6 步，讓本機程式能帶金鑰收到聊天回覆。要接公司代理再做第 7 步。最後的 vLLM 效能比較可另排時間。

| 在哪裡操作 | 要完成的事 | 何時可以往下走 |
| --- | --- | --- |
| 終端 A，專案根目錄 | 檢查環境、模型、跑驗收 | 本次指令成功結束，報告最外層是 `pass` |
| 終端 A，同一個 shell | 設定金鑰、啟動 API | 服務載入完成，保留這個前景程序 |
| 終端 B，同一台主機 | 檢查權限、聊天、串流與監控 | 健康檢查 200，模型清單無金鑰 401、有金鑰 200，串流正常結束 |

> 以下數字是通過條件。正式 30B 在你的 A100 上是否通過，以當次輸出為準。這份流程不會自動安裝套件、切換公司流量或啟動 vLLM。

## 1. 終端 A · 更新程式與確認環境

已經拉到最新 `main`，或使用解開的離線 bundle，可略過 Git 指令。若有公司套件定版等本機變更，先看差異並保留。更新失敗先處理衝突，不要重設工作目錄。

```bash
git status --short --branch
git switch main
git pull --ff-only origin main
git log -1 --oneline
```

在專案根目錄執行。沿用已經可用的虛擬環境，不必重新 `uv sync` 或跑全套 pytest。若換了終端，要重新設定環境與第 2 步的路徑。

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOBOGGAN_PROFILE=default
python --version
command -v python
uv --version
nvidia-smi
python -m tools.check_gpu
```

確認 Python 來自這份 `.venv`，`tools.check_gpu` 最外層的 `status` 是 `pass`。它會使用 `uv pip check --offline`，也會實際執行 BF16 矩陣運算。保留排程器分配的 `CUDA_VISIBLE_DEVICES`。檢查報告的 `bf16.devices` 只有一張 A100 80 GB，確認沒有其他工作占用這張卡。若有問題，先查 `dependencies`、`packages`、`cuda`、`bf16` 各項結果。

## 2. 終端 A · 指向本機模型

把第一行換成存放 `config.json` 和所有分片的目錄。使用公司允許的離線管道準備 `meta-models/Muse-Glimmer-1.5-30B`，固定版本 `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`。需要原始 BF16 權重，量化版或其他版本無法通過檢查。

```bash
export MODEL=/models/Muse-Glimmer-1.5-30B
export VERIFY_DIR="$PWD/work/verify-muse"
ls -lh "$MODEL"
cat configs/muse.sha256
mkdir -p "$VERIFY_DIR"
df -h "$VERIFY_DIR"
```

對照[檔案清單](../configs/muse.sha256)。應有 12 片 `model-00001-of-00012.safetensors` 至 `model-00012-of-00012.safetensors`，以及下列七份檔案。

```text
config.json                 generation_config.json
tokenizer.json              tokenizer_config.json
chat_template.jinja         processor_config.json
model.safetensors.index.json
```

驗收目錄至少要有 **8 GiB 可用空間**，不含權重。若空間不足，改用其他可寫入的絕對路徑設定 `VERIFY_DIR`，重做 `mkdir` 與 `df`。驗收目錄與模型目錄不能相同或互相包含。同一個驗收目錄一次只跑一份。原始資料、日誌、金鑰與內部路徑留在本機。

## 3. 終端 A · 一次執行六階段驗收

先停止占用同一張卡的舊服務。Muse 請用 `tools.verify_muse`，`tools.verify_a100` 是 Qwen 的驗收工具。

```bash
python -m tools.verify_muse --model-dir "$MODEL" --work-dir "$VERIFY_DIR"
```

| 階段 | 驗證內容 |
| --- | --- |
| `gpu` | 重查套件與硬體，確認僅一張 A100、sm80、80 GB、原生 BF16 |
| `weights` | 核對設定、分詞器、模板、權重清單、每片 SHA256、張量名稱與形狀。完整讀取檔案時 GPU 使用率可能很低 |
| `reference` | Hugging Face 先跑一題再跑其餘 19 題。記錄各層輸出、最後位置分數、生成編號與前兩名差距 |
| `compare` | Toboggan 20/20 題含跨視窗逐層比對。BF16 相對 L2 誤差小於 0.01，從第一個輸出到停止符或 256 步，所有編號須相同，近似同分仍算失敗 |
| `batch` | 2、4、8 筆並行各測正序和倒序 18/18、長短交錯 4/4，每題固定 64 步，對照同卡單跑 |
| `http` | 程序內測試模型別名、健康狀態、聊天與補全、公開回覆、串流、用量、8,191 加 1 的邊界及超長拒絕 |

後四步使用獨立程序，依序載入和釋放模型。每個耗時步驟每 30 秒印一次執行時間。**最後的 `http` 不會留下正在監聽的 API 服務**，金鑰及實際連線在第 5、6 步測試。

## 4. 判讀報告、診斷與續跑

程序結束後在終端 A 執行。執行期間也可以在終端 B 進入專案根目錄，先設定與 A 相同的 `VERIFY_DIR` 再讀報告。終端間不共用環境變數。

```bash
cat "$VERIFY_DIR/report.json"
```

- **成功**。確認本次命令成功結束、最外層 `status` 為 `pass`、`last_success` 為 `http`，且六個階段都為 `pass`。此時 `vllm` 仍是 `unverified`，`rollout` 仍是 `false`，可以繼續本機測試。
- **執行中**。`current` 是目前階段。不要同時再開第二份。若程序已被強制終止，報告可能停在 `running`。
- **失敗**。停在這一步。先看終端錯誤與 `stages` 內該步的 `exit_code`。沒有新報告時先查路徑與寫入權限，別把舊報告當成本次通過。

| 失敗位置 | 優先檢查 |
| --- | --- |
| `gpu` | 重跑第 1 步的 `python -m tools.check_gpu`，核對可見卡數、型號、顯存與套件 |
| `weights` | 對照第 2 步的版本、缺漏或多出的分片，以及終端列出的不符檔名 |
| `reference` | 查工作磁碟與空閒顯存。先確認沒有舊服務或其他驗收程序 |
| `compare` | 查看 `compare.json` 的首個差異，保留報告與對照資料，勿放寬誤差門檻 |
| `batch` | 查看 `batch.json` 的 `failed_concurrency`、各級結果與顯存不足訊息 |
| `http` | 查看 `http.json` 和日誌，確認是哪個請求或邊界失敗 |

後四步在驗收目錄下各有同名的 `.log` 與 `.json`。以下以 `compare` 為例，改成實際失敗的階段。若程序提早退出，詳細結果可能尚未寫入 JSON。

```bash
stage=compare
tail -n 80 "$VERIFY_DIR/$stage.log"
less "$VERIFY_DIR/$stage.json"
```

修正後，在終端 A 用**相同目錄重跑第 3 步原指令**。每次重查 GPU 和權重，再核對程式、版本、硬體、輸入與輸出摘要。從第一個失敗或失效的步驟整批重跑。只有確定要重做全部驗收時才加 `--fresh`。需要保留前次紀錄時，先另存備份或指定新目錄。

## 5. 終端 A · 設定服務金鑰並啟動

使用一把專用的後端金鑰。建議由公司的祕密管理系統產生並注入 `TOBOGGAN_API_KEY`，可用至少 32 個隨機位元組編碼為 URL-safe 字串。若已注入，跳過輸入指令。否則在 Bash 單獨執行下一行，輸入金鑰後按 Enter。輸入內容不會顯示，請勿把金鑰寫進指令、網址或 Git。

```bash
read -r -s -p 'Service key: ' TOBOGGAN_API_KEY
```

確認已設定再啟動。先綁定本機，並行上限 1 筆。第一次載入會再次核對分片摘要並檢查快取容量。8,192 是輸入與輸出合計上限。保持終端 A 執行，另開終端 B。

```bash
TOBOGGAN_API_KEY="${TOBOGGAN_API_KEY:?請先設定服務金鑰}" \
  python -m engine.server --model "$MODEL" \
  --host 127.0.0.1 --port 8000 --served-model-name muse \
  --max-model-len 8192 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser muse
```

若出現連接埠被占用，先確認既有程序。若改用其他連接埠，第 6 步的網址也要同步修改。若顯存不足，先檢查其他工作與已啟動的模型副本。此模型需要預設 profile、原生 BF16 CUDA，勿套用 Qwen 的解析器或 sm89 加速選項。

## 6. 終端 B · 從 HTTP 驗證到串流

在同一台 A100 主機的另一個 Bash 終端操作。先做兩個不帶金鑰的檢查。

```bash
BASE_URL=http://127.0.0.1:8000
curl --noproxy 127.0.0.1 -i "$BASE_URL/health"
curl --noproxy 127.0.0.1 -i "$BASE_URL/v1/models"
```

1. 健康檢查預期 **200**，本文為空。連不上時先看終端 A 是否仍在載入。503 表示引擎尚不可用。
2. 模型清單預期 **401** 且包含 `WWW-Authenticate: Bearer`。若回 200，請停止對外接入，核對金鑰是否在啟動前設定、網址與連接埠是否指向本次服務。

若終端 B 沒有注入金鑰，單獨執行這一行，輸入與終端 A 相同的值。

```bash
read -r -s -p 'Service key: ' TOBOGGAN_API_KEY
```

用 Bash 函式從標準輸入傳送認證標頭，避免把金鑰放在 curl 的命令列參數。後續區塊都在這個終端執行，函式只用於這個本機服務。

```bash
muse_curl() {
  printf 'Authorization: Bearer %s\n' "${TOBOGGAN_API_KEY:?請先設定服務金鑰}" |
    curl --noproxy 127.0.0.1 -sS --header @- "$@"
}
muse_curl -i "$BASE_URL/v1/models"
```

這次應回 **200**，且 `data` 中有 `id` 為 `muse` 的模型。若仍回 401，檢查兩端金鑰與是否只有一個 Bearer 標頭。

### 一般聊天

```bash
muse_curl -i "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse","messages":[{"role":"user","content":"請用一句話介紹台北。"}],"temperature":0,"reasoning_effort":"low","max_tokens":512,"stream":false}'
```

期望 HTTP 200。查看 `choices[0].message.content`、`finish_reason` 與 `usage` 的輸入和輸出數量。若回答為空且因長度停止，模型可能在公開回答前已用完輸出額度。檢查剩餘長度再試。

### 串流聊天與監控

```bash
muse_curl -i -N "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse","messages":[{"role":"user","content":"請解釋什麼是 Kubernetes。"}],"temperature":0,"reasoning_effort":"low","max_tokens":512,"stream":true,"stream_options":{"include_usage":true}}'
```

應收到 `text/event-stream`，文字片段和用量事件之後以 `data: [DONE]` 結束。再檢查監控端點。

```bash
muse_curl -i "$BASE_URL/metrics"
```

預期 HTTP 200 和 Prometheus 文字指標。測試完可在終端 B 執行 `unset TOBOGGAN_API_KEY`。若暫時不用服務，在終端 A 按 Ctrl+C，等程序退出，再用 `nvidia-smi` 確認顯存已釋放。

## 7. 選用 · 接入公司代理

優先在 A100 同機由 TLS 反向代理接收 HTTPS，再轉送到 `127.0.0.1:8000`。Toboggan 本身提供 HTTP。若需要從別台主機直達後端，先準備已加密通道與來源限制，僅允許指定代理連入。停止舊服務後，把第 5 步的 `--host` 改為分配的內網位址並重啟。若只綁內網位址，回環網址將無法使用。

| 代理端設定 | 填入的值 |
| --- | --- |
| 協定 | OpenAI 相容 Chat Completions |
| Base URL | 對應這個服務的 HTTPS 網址，以 `/v1` 結尾 |
| 模型名稱 | `muse` |
| 後端憑證 | 與服務相同的金鑰，轉送單一 `Authorization: Bearer <key>` |
| 串流 | 關閉代理緩衝，確認文字陸續出現且收到結束事件 |

上游負責使用者身分、權限與配額。後端金鑰留在代理端，前端使用者使用自己的上游憑證。監控端也要帶後端金鑰。用公司批准的測試用戶端經代理重測聊天與串流。先測 1 筆，再視顯存和延遲將第 5 步的 `--max-num-seqs` 調為 2、4、8，每次停止舊程序再重啟。換鑰也要重啟並同步更新上游。詳細規則見[服務金鑰說明](server-auth.md)。

聊天請用 `/v1/chat/completions`。它只顯示公開段落，私人思考不回傳。工具只回傳已解析的呼叫，支援 auto 和 none。應用端需自行授權及執行，再以 tool_call_id 回填。對數字與字串有歧義的參數請在 schema 明列單一型別。純文字補全 `/v1/completions` 直接回傳續寫內容，沒有聊天的收件人過濾，勿作聊天介面。測試資料與私有報告留在本機。

本服務不支援 Responses API。正式 30B 輸出、A100 速度及與 vLLM 的相容性仍待實測。

### 交接前核對

- [ ] 已記下本次程式版本，六階段驗收都通過，保留本機報告。
- [ ] 服務已就緒，模型清單拒絕匿名存取，正確金鑰可讀取 `muse`。
- [ ] 聊天收到公開文字與用量，串流逐步傳送並正常結束，監控可讀取指標。
- [ ] 若要接入公司代理，已經過加密通道重測，確認可以停用測試路由，原有流量不受影響。

## 同卡比較 Toboggan 與 vLLM

這一步可在日後進行。先在終端 A 停止原服務，確認 GPU 已釋放，執行 `unset TOBOGGAN_API_KEY`。在隔離的測試環境操作，兩個臨時服務只開放回環連線，使用匿名請求。

確認有核准且支援此模型、接受下列參數的 vLLM 環境。沿用原本的專案 Python，只在啟動對照服務時呼叫另一個環境的 vLLM。兩者共用分配到的同一張 A100，不同服務不會同時啟動。需要 uv、nvidia-smi、CUDA、Linux 程序群組及本機回環連線。不要在有其他工作負載的卡上量測。

```bash
python -m tools.bench.muse \
  --model-dir "$MODEL" \
  --vllm /path/to/approved-vllm/bin/vllm \
  --concurrency 8 --rounds 3 --work-dir work/muse-pair
```

這條指令會先跑第 3 步的單卡驗收，重用通過檢查的同版結果。只有驗收通過後才進入效能比較。沒有 vLLM 時只做前面的功能驗證。每次量測指定新的空目錄，驗收紀錄使用同層的 `verify-muse` 目錄。若第 2 步改過路徑，請將比較目錄放在該目錄旁邊，並保留 `verify-muse` 這個驗收目錄名稱才能重用。若中斷或 vLLM 版本不支援模型或旗標，保留已產生的報告和各輪日誌。處理原因後換一個空目錄重跑，不將不同設定的資料拼在一起。

兩個服務都只在 127.0.0.1 的臨時連接埠提供服務。固定單卡 BF16、8,192 總長、停用前綴重用、同一服務別名、相同的輸入編號及到達時刻。用 `/v1/completions` 送入已套好官方模板的編號，排除兩台服務各自套模板的差異。每個服務每輪啟動一次，先檢查健康與模型，再用獨立短題暖機。先後順序逐輪互換，確認前一組程序離開後才進下一次。若任一服務起不來，查該輪的 .log，請勿回退到其他模型作比較。

| 流量 | 每輪每個引擎的 8 筆請求 | 目的 |
| --- | --- | --- |
| Chatbot | 0 至 800 毫秒依序抵達，含中文、多輪與工具結果 | 短對話排隊時的第一段等待 |
| RAG | 兩種長文輪替，每 75 毫秒來一筆，共 19,196 個輸入編號 | 較長前文的讀入和生成 |
| Batch | 同時抵達，固定 8 種題目 | 大量工作一起到達時的吞吐 |

均為固定題組的合成排程，每題強制 64 個輸出，溫度為零，並非線上流量實錄。可以另用 1、2 或 4 筆並行做獨立實驗。每筆延遲從排定的到達時間開始算，包含客戶端佇列。TTFT 以第一則有 choice 的串流事件估計，另報第一段非空文字時間。TPOT 以第一和最後一個 choice 的時間差除以輸出數減一估計。合併成一包時無法可靠估算該值。

在比較目錄的 `comparison.json` 先看 status、各輪與各請求記錄，再看 comparison.workloads。服務啟動含各自載入與預檢時間，暖機分列，不混入穩態吞吐。peak_mib 是每 0.5 秒抽樣的整張卡已用顯存，可能漏掉短暫尖峰。輸出雜湊比較的是可見文字，不能替代 K 的逐編號比對。冷啟動不保證作業系統檔案快取為空。

- 未完成、缺列、失敗請求或統計對不起來時，該次不能通過。
- output_mismatch 表示輸出不相符。slower 表示有測量指標落後。undecided 表示缺可靠樣本或波動重疊，請增加輪數再測。
- meets_baseline 只代表這些設定下通過比較，沒有自動切換流量的授權。還要看 [Roadmap](ROADMAP.md) 的穩定性與回退條件。

## 本機運算實驗

若已完成 M5-B 的微型模型基準，可以另外執行 `python -m tools.bench.muse_decode --golden work/muse-golden`。只有一個查詢而且提供的鍵都在可見範圍內，才可以略過遮罩。保留預設參考路徑，選用版本僅由實驗入口啟用，不會改動服務預設。這是 CPU 單一運算比較，沒有使用 vLLM。
